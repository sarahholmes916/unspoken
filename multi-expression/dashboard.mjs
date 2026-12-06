import { AdaptiveCalibration } from './adaptive.mjs';
import { EXPRESSIONS, EXPRESSION_IDS, LABELS, configure } from './config.mjs';
import { calibrateNeutral, detectExpressions } from './detection.mjs';
import { createEventTracker } from './events.mjs';
import { interpretReaction, createExpressionFeedback, generateLLMContext } from './reactions.mjs?v=expression-review-1';
import { createBlinkTracker } from './blink.mjs';
import { mountGuidedCalibration } from './guided-ui.mjs';
import { buildProtocol, promptAt, evaluateFrames, framesToCSV, toCSV } from './experiments.mjs';

const displayName = id => EXPRESSIONS[id]?.name ?? 'Neutral';
const number = value => value === null || value === undefined ? '—' : value.toFixed(3);
const percent = value => value === null ? 'n/a' : `${(value * 100).toFixed(1)}%`;
const clone = value => JSON.parse(JSON.stringify(value));

export function mountMultiExpression(root, { legacyBusy = () => false } = {}) {
  root.innerHTML = `
    <h2>06 / Multi-Expression Tracking</h2>
    <p>Observe facial movements together. Scores are unitless model outputs, not emotion probabilities. Borderline or missing evidence is marked uncertain.</p>
    <div class="multi-settings">
      <label>Persistence (frames)<input id="multi-persistence" type="number" min="1" max="30" step="1" value="3"></label>
      <label>Cooldown (ms)<input id="multi-cooldown" type="number" min="0" max="30000" step="100" value="2000"></label>
    </div>
    <div class="controls"><button id="multi-calibrate" disabled>Quick neutral-only calibration (5 seconds)</button><button id="multi-clear-cal">Clear multi-expression calibration</button></div>
    <div id="multi-cal-status" class="status" aria-live="polite">Start the webcam, then hold a relaxed, neutral face for five seconds. This calibration is separate from the original brow experiment.</div>
    <div id="multi-cards" class="multi-grid">${LABELS.map(id => `<div class="expression-card" id="multi-card-${id}" data-status="uncertain"><h3>${displayName(id)}</h3><strong id="multi-score-${id}">—</strong><div class="bar"><div class="fill" id="multi-bar-${id}"></div></div><div class="subline" id="multi-threshold-${id}">Threshold: —</div><span class="pill" id="multi-state-${id}">Uncertain</span><div class="subline" id="multi-event-${id}"></div></div>`).join('')}</div>
    <div class="status" id="multi-detected" aria-live="polite">Uncertain / no face measurements available.</div>
    <div class="subline" id="multi-blink-status">Blinks: 0. Blinks are tracked separately and never trigger reaction events.</div>
    <p class="note">Neutral score is the smallest threshold-minus-score margin across the five movements; its criterion is a margin above 0.010. It is not a separate model prediction.</p>
    <details class="multi-details"><summary>Inspect raw blendshapes and calibration safeguards</summary>
      <p>Neutral mean + 3 SD; minimum SD 0.010, threshold floor 0.030. Calibration needs 30 samples spanning at least 4 seconds. SD above 0.10, mean above 0.45, or a threshold above 0.95 marks that calibration unreliable. The 0.010 uncertainty band prevents borderline scores being treated as definite evidence.</p>
      <pre id="multi-cal-json" class="multi-json">No multi-expression calibration yet.</pre><pre id="multi-raw" class="multi-json">No raw measurements.</pre>
    </details>
    <hr style="border:0;border-top:1px solid #e5edf1;margin:22px 0">
    <div id="multi-guided-root"></div>
    <hr style="border:0;border-top:1px solid #e5edf1;margin:22px 0">
    <h2>07 / Expression events & optional feedback</h2>
    <p class="help">Click an event photo to review and mark whether the detected expression is correct. Photos are captured when an event is confirmed, stay only in this tab, and are excluded from all exports. The latest 200 photos are retained until reload.</p>
    <p class="help">Events require consecutive decoded frames. Each sustained expression produces one event. A gap over 500 ms breaks persistence. No LLM is called.</p>
    <label class="help"><input id="multi-feedback-enabled" type="checkbox"> Show expression review</label>
    <div id="multi-feedback" class="multi-feedback" hidden>
      <label for="multi-feedback-event">Choose an event to review</label><select id="multi-feedback-event"></select>
      <img id="multi-review-photo" class="multi-review-photo" alt="Webcam snapshot when the selected expression was confirmed" hidden>
      <p id="multi-photo-status" class="help"></p>
      <p id="multi-feedback-prompt">Waiting for a confirmed expression event.</p>
      <div id="multi-feedback-actions" class="controls">
        <button data-feedback="yes">Yes</button><button data-feedback="no">No</button>
      </div>
      <label for="multi-note">Optional note (stored only with your response)</label><input id="multi-note" maxlength="1000" placeholder="Optional details about the detection">
      <div id="multi-feedback-status" class="help" aria-live="polite"></div>
    </div>
    <div class="tablewrap"><table><thead><tr><th>Photo / review</th><th>Recent event</th><th>Score / delta</th><th>Duration</th><th>Status</th></tr></thead><tbody id="multi-events"><tr><td colspan="5">No confirmed events yet.</td></tr></tbody></table></div>
    <details class="multi-details"><summary>Structured context for a future LLM</summary><pre class="multi-json" id="multi-context">No event selected.</pre></details>
    <hr style="border:0;border-top:1px solid #e5edf1;margin:22px 0">
    <h2>08 / Multi-expression guided experiment</h2>
    <div class="multi-settings"><label>Threshold mode<select id="multi-mode"><option value="fixed">Fixed thresholds</option><option value="personalized">Neutral-only calibration</option><option value="adaptive">Adaptive personalized calibration</option><option value="trial">Trial-based calibration (guided)</option></select></label></div>
    <div class="status" id="multi-active-method" aria-live="polite"></div>
    <p class="help">Choose your calibrated method before starting. This selection also controls live tracking in part 6 and events in part 7. Calibrate in part 6 first to use either calibration option.</p>
    <p class="help">Choose movements to perform intentionally. Neutral cues alternate with selected movements when enabled. Prompted labels are approximate instructions, not manually verified ground truth.</p>
    <fieldset class="multi-choices"><legend>Prompted expressions</legend>${LABELS.map(id => `<label><input type="checkbox" name="multi-label" value="${id}" checked> ${displayName(id)}</label>`).join('')}</fieldset>
    <div class="multi-settings"><label>Rounds<input id="multi-rounds" type="number" min="1" max="5" step="1" value="1"></label><label>Seconds per cue<input id="multi-seconds" type="number" min="2" max="15" step="1" value="5"></label><label>Exclude transition (ms)<input id="multi-transition" type="number" min="0" max="14000" step="100" value="600"></label></div>
    <div class="controls"><button class="primary" id="multi-run" disabled>Run multi-expression experiment</button><button id="multi-stop" disabled>Stop and keep partial recording</button></div>
    <div class="guide"><strong id="multi-cue">Ready for an experiment</strong><small id="multi-cue-detail">Select the expressions and start the webcam.</small><div class="progress multi-progress"><div id="multi-progress"></div></div></div>
    <div class="multi-settings"><label>Review recording<select id="multi-session"><option value="">No recordings</option></select></label></div>
    <div id="multi-evaluation" class="multi-empty">No multi-expression measurements recorded.</div>
    <div class="export"><button id="multi-json-export">Download full session JSON</button><button id="multi-csv-export" disabled>Download selected frames CSV</button><button id="multi-events-export" disabled>Download events + feedback CSV</button></div>
    <p class="note">Recordings and feedback remain in this tab until reload. Export to retain them. JSON includes all recordings, all retained raw coefficients, calibration samples, settings, event links, user self-reports, and fixed/personalized comparison metrics. Original brow exports remain above.</p>`;

  const $ = id => root.querySelector(`#${id}`);
  let config = configure(), profile = null, calibration = null, live = false, run = null;
  let collectionHooks = null;
  const adaptive = new AdaptiveCalibration();
  let suppressUntilNeutral = false;
  let trackerGeneration = 0;
  const sessionId = `multi-${Date.now()}`;
  let tracker = createEventTracker(config, `${sessionId}-${trackerGeneration}`);
  let lastRender = -Infinity, lastFrameTime = null, lastDetection = detectExpressions(null), lastSummary = '';
  const events = [], recordings = [], calibrations = [], blinkEvents = [];
  // Keep images separate from event records so no export or LLM context contains them.
  const snapshots = new Map(), noteDrafts = new Map();
  function captureSnapshot() {
    const video = root.ownerDocument.getElementById('video');
    if (collectionHooks?.disablePhotos?.() || !live || !video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
    try {
      const canvas = document.createElement('canvas');
      canvas.width = 480; canvas.height = Math.round(480 * video.videoHeight / video.videoWidth);
      const context = canvas.getContext('2d');
      context.translate(canvas.width, 0); context.scale(-1, 1);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL('image/jpeg', 0.75);
    } catch { return null; }
  }
  let blinkTracker = createBlinkTracker(config, `${sessionId}-b0`), lastBlink = { active: false, suppressed: false }, wasGuided = false, lastMethodText = '';
  const guided = mountGuidedCalibration($('multi-guided-root'), {
    isLive: () => live, otherBusy: () => Boolean(calibration || run || collectionHooks?.busy()) || legacyBusy(), getConfig: () => config, getModelInfo: () => globalThis.__unspokenModelInfo ?? null,
    onProfileChange: next => {
      profile = next; adaptive.attach(next); seedOriginals(); $('multi-cal-json').textContent = next ? JSON.stringify(next, null, 2) : 'No active calibration.';
      rebuildTracker(); render(detectExpressions(lastDetection.raw_blendshapes, profile, { ...config, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds }), epoch());
    } });
  const epoch = () => performance.timeOrigin + performance.now();
  const busy = () => Boolean(calibration || run || guided?.isBusy() || collectionHooks?.busy());
  const selectedRecording = () => recordings.find(r => r.id === $('multi-session').value);
  const selectedEvent = () => events.find(e => e.id === $('multi-feedback-event').value);
  function seedOriginals() {
    adaptive.samples=adaptive.samples.filter(s=>s.source!=='original');
    const source = guided.exportData();
    const relevant = source.sessions.filter(s => s.kind !== 'test' && profile?.trial?.session_ids?.includes(s.summary.id));
    const groups = new Map();
    for (const session of relevant) for (const f of session.frames) {
      if (!f.face_present || !['neutral','rest','hold'].includes(f.phase)) continue;
      if (f.phase === 'hold' && f.segment_elapsed_ms < config.guided.onsetGraceMs) continue;
      if (f.phase === 'rest' && f.segment_elapsed_ms < config.guided.transitionMs) continue;
      const key = `${session.summary.id}-${f.trial_id}-${f.phase}`;
      if (!groups.has(key)) groups.set(key, []); groups.get(key).push(f);
    }
    const quick = calibrations.find(c=>c.profile_id===profile?.profile_id);
    if (quick) groups.set('neutral-quick', quick.samples.map(f=>({timestamp:f.timestamp,raw_blendshapes:f.blendshapes,face_present:true,phase:'neutral'})));
    for(const [key, frames] of groups) for(const id of EXPRESSION_IDS) {
      const positive=frames[0].phase==='hold' && frames[0].prompted_label===id;
      if(frames[0].phase==='hold'&&!positive&&frames[0].prompted_label!=='blink')continue;
      adaptive.samples.push({event_id:key,source:'original',expression:id,positive,weight:1,frames:frames.map(f=>({timestamp:f.timestamp,raw:f.raw_blendshapes,valid:f.face_present,blink:{suppressed:f.prompted_label==='blink'}}))});
    }
  }
  function rebuildTracker() {
    tracker.reset(epoch(), 'settings_changed');
    tracker = createEventTracker(config, `${sessionId}-${++trackerGeneration}`);
    // Trial-based mode uses the blink thresholds learned during guided blink trials, if any.
    const frozen=collectionHooks?.bundle();
    const learned = (frozen?.mode??$('multi-mode').value) === 'trial' ? (frozen?.profile??profile)?.trial?.blink?.config : null;
    blinkTracker = createBlinkTracker(learned ? { ...config, blink: { ...config.blink, ...learned } } : config, `${sessionId}-b${trackerGeneration}`);
  }
  function controls() {
    $('multi-calibrate').disabled = !live || busy() || legacyBusy();
    $('multi-run').disabled = !live || busy() || legacyBusy();
    $('multi-stop').disabled = !run;
    for (const id of ['multi-clear-cal', 'multi-mode', 'multi-persistence', 'multi-cooldown', 'multi-rounds', 'multi-seconds', 'multi-transition']) $(id).disabled = busy();
    root.querySelectorAll('[name="multi-label"]').forEach(el => { el.disabled = busy(); });
    $('multi-events-export').disabled = !events.length;
    guided.refresh();
  }
  function describeMethod() {
    const mode = $('multi-mode').value, name = profile?.name ?? 'unnamed';
    if (mode === 'adaptive') return `Adaptive personalized calibration ? version ${adaptive.version}. ${profile ? '' : 'Calibrate first.'}`;
    if (mode === 'fixed') return 'Active threshold method: FIXED thresholds (no calibration needed).';
    if (mode === 'personalized') return profile?.valid ? `Active threshold method: NEUTRAL-ONLY calibration (mean + 3 SD), profile “${name}”.` : 'Active threshold method: NEUTRAL-ONLY calibration, but no valid neutral calibration exists, so signals are uncertain.';
    return profile?.trial ? `Active threshold method: TRIAL-BASED calibration, profile “${name}” (${profile.trial.quality.overall}). Provisional expressions use their neutral-baseline threshold.` : 'Active threshold method: TRIAL-BASED calibration, but the active profile has no guided trial data, so signals are uncertain.';
  }
  function render(detection, timestamp) {
    const methodText = describeMethod(); if (methodText !== lastMethodText) { $('multi-active-method').textContent = methodText; lastMethodText = methodText; }
    const blinkCount = blinkEvents.filter(b => b.category === 'blink').length, lastB = blinkEvents.at(-1);
    $('multi-blink-status').textContent = `Eyes ${lastBlink.active ? 'closing (blink in progress)' : 'open'} · blinks logged: ${blinkCount}${lastB ? ` · last ${lastB.category.replace('_', ' ')} ${lastB.duration_ms.toFixed(0)} ms` : ''} · blinks never trigger reaction events.`;
    for (const id of LABELS) {
      const measurement = detection.expressions[id], state = tracker.states[id];
      $(`multi-card-${id}`).dataset.status = measurement.status;
      $(`multi-score-${id}`).textContent = number(measurement.score);
      $(`multi-bar-${id}`).style.width = `${Math.max(0, Math.min(1, measurement.score ?? 0)) * 100}%`;
      $(`multi-threshold-${id}`).textContent = `Threshold: ${number(measurement.threshold)} · Personalized: ${number(measurement.personalized_threshold)}`;
      $(`multi-state-${id}`).textContent = measurement.status.replaceAll('_', ' ');
      $(`multi-state-${id}`).className = `pill${measurement.detected ? ' good' : ''}`;
      $(`multi-event-${id}`).textContent = state ? `${state.status} · ${state.duration_ms.toFixed(0)} ms · Δ ${number(measurement.delta)}${id === 'squint' && lastBlink.suppressed ? ' · held during blink' : ''}` : 'Derived from all five movement criteria';
    }
    const detected = EXPRESSION_IDS.filter(id => detection.expressions[id].detected);
    const summary = detected.length ? `Detected expressions: ${detected.map(id => `${displayName(id)}: ${number(detection.expressions[id].score)}`).join(' · ')}${detection.quality === 'uncertain' ? ' · Other signals uncertain.' : ''}`
      : detection.expressions.neutral.detected ? 'Neutral / no significant expression detected.' : 'Uncertain / incomplete, uncalibrated, or borderline evidence.';
    // Live regions update on label changes; numerical scores remain visible on the cards.
    const summaryKey = `${detected.join(',')}:${detection.quality}:${detection.expressions.neutral.status}`;
    if (summaryKey !== lastSummary) { $('multi-detected').textContent = summary; lastSummary = summaryKey; }
    if ($('multi-raw').parentElement.open) $('multi-raw').textContent = JSON.stringify(detection.raw_blendshapes, null, 2);
    renderEvents();
    lastRender = timestamp;
  }
  function renderEvents() {
    // Preserve keyboard focus while a review button is being used.
    if ($('multi-events').contains(document.activeElement)) return;
    $('multi-events').replaceChildren();
    if (!events.length) {
      const row = document.createElement('tr'), cell = document.createElement('td'); cell.colSpan = 5; cell.textContent = 'No confirmed events yet.'; row.append(cell); $('multi-events').append(row);
    }
    for (const event of events.slice(-6).reverse()) {
      const row = document.createElement('tr');
      const photoCell = document.createElement('td'), review = document.createElement('button');
      review.type = 'button'; review.dataset.reviewEvent = event.id;
      review.setAttribute('aria-label', `Review ${displayName(event.expression)} at ${new Date(event.timestamp).toLocaleTimeString()}`);
      const snapshot = snapshots.get(event.id);
      if (snapshot) {
        const img = document.createElement('img'); img.src = snapshot; img.alt = 'Review event photo'; img.className = 'multi-event-photo'; review.append(img);
      } else review.textContent = 'Review (no photo)';
      photoCell.append(review); row.append(photoCell);
      for (const text of [`${displayName(event.expression)} · ${Math.max(0, Math.floor((epoch() - event.timestamp) / 1000))} seconds ago · ${new Date(event.timestamp).toLocaleTimeString()}`, `${number(event.score)} / ${number(event.delta)}`, `${event.duration_ms.toFixed(0)} ms`, event.user_feedback ? `${event.status} · ${event.user_feedback.reaction_label.replaceAll('_', ' ')}` : event.status]) {
        const cell = document.createElement('td'); cell.textContent = text; row.append(cell);
      }
      $('multi-events').append(row);
    }
    const event = selectedEvent();
    $('multi-context').textContent = event ? JSON.stringify(generateLLMContext(event, event.user_feedback), null, 2) : 'No event selected.';
  }
  function refreshFeedback() {
    const event = selectedEvent();
    const snapshot = event && snapshots.get(event.id);
    $('multi-review-photo').hidden = !snapshot;
    if (snapshot) $('multi-review-photo').src = snapshot;
    else $('multi-review-photo').removeAttribute('src');
    $('multi-photo-status').textContent = snapshot ? 'Photo at event confirmation (mirrored like your webcam preview).' : 'No photo available for this event. Older photos may have been cleared.';
    $('multi-feedback-prompt').textContent = event ? `Detected ${displayName(event.expression).toLowerCase()}. Is this expression correct?` : 'Waiting for a confirmed expression event.';
    $('multi-feedback-status').textContent = event?.expression_feedback ? `Saved: ${event.expression_feedback.correct ? 'Yes ? expression is correct' : 'No ? expression is incorrect'}.` : '';
    $('multi-note').value = noteDrafts.get(event?.id) ?? event?.expression_feedback?.note ?? '';
    $('multi-feedback-actions').querySelectorAll('button').forEach(button => { button.disabled = !event; });
    renderEvents();
  }
  function addEvents(newEvents, detection, timestamp) {
    if (!newEvents.length) return;
    const active = Object.values(tracker.states).map(s => s.active_event).filter(Boolean);
    const snapshot = captureSnapshot();
    for (const event of newEvents) {
      Object.assign(event, { profile_id: profile?.profile_id ?? null, calibration_version: adaptive.version, recording_id: run?.id ?? null, raw_blendshapes: { ...detection.raw_blendshapes },
        interpretation: interpretReaction(active), feedback_history: [] });
      events.push(event);
      if (snapshot) snapshots.set(event.id, snapshot);
      while (snapshots.size > 200) snapshots.delete(snapshots.keys().next().value);
      const option = document.createElement('option'); option.value = event.id;
      option.textContent = `${displayName(event.expression)} · ${new Date(timestamp).toLocaleTimeString()}`;
      $('multi-feedback-event').append(option);
    }
    // Keep the selected event stable while the user is answering.
    if (events.length === newEvents.length) $('multi-feedback-event').value = events[0].id;
    refreshFeedback(); controls();
  }
  function completeCalibration(timestamp) {
    const attempt = calibration;
    profile = Object.assign(calibrateNeutral(attempt.samples, config), { profile_id: `quick-${Math.round(timestamp)}`, name: `Quick neutral-only ${new Date(timestamp).toLocaleTimeString()}`, method: 'neutral_only_5s' });
    calibrations.push({ ...clone(profile), started_at: attempt.start, completed_at: timestamp, samples: attempt.samples });
    calibration = null;
    $('multi-cal-json').textContent = JSON.stringify(profile, null, 2);
    const invalid = EXPRESSION_IDS.filter(id => !profile.expressions[id].valid);
    $('multi-cal-status').textContent = invalid.length ? `Calibration unreliable for ${invalid.map(displayName).join(', ')}. Check lighting, center your face, relax, and retry. Unreliable personalized signals stay uncertain.` : `Calibration complete: ${profile.sample_count} frames. Personalized thresholds are shown on each card. Choose Personalized thresholds to use them.`;
    guided.addProfile(profile, 'neutral-only'); // new entry; earlier profiles are kept
    rebuildTracker(); controls();
  }
  function finishRun(status, timestamp) {
    if (!run) return;
    run.status = status; run.finished_at = timestamp;
    tracker.reset(timestamp, 'experiment_finished');
    run = null;
    $('multi-cue').textContent = status === 'complete' ? 'Experiment complete' : 'Partial recording retained';
    $('multi-cue-detail').textContent = 'Review metrics and export your measurements below.';
    if (status === 'complete') $('multi-progress').style.width = '100%';
    renderEvaluation(); controls();
  }
  function tick(timestamp) {
    collectionHooks?.tick(timestamp);
    guided.tick(timestamp);
    if (calibration) {
      const remaining = config.calibration.durationMs - (timestamp - calibration.start);
      if (remaining <= 0) completeCalibration(timestamp);
      else $('multi-cal-status').textContent = `Calibrating neutral face: ${(remaining / 1000).toFixed(1)} s remaining · ${calibration.samples.length} measured frames.`;
    }
    if (run) {
      const elapsed = timestamp - run.started_at;
      if (elapsed >= run.duration_ms) finishRun('complete', timestamp);
      else if (elapsed < 0) {
        $('multi-cue').textContent = `Starting in ${Math.ceil(-elapsed / 1000)}…`;
        $('multi-cue-detail').textContent = 'Center your face and prepare for the first cue.';
      } else {
        const prompt = promptAt(run.protocol, elapsed);
        $('multi-cue').textContent = prompt.label === 'neutral' ? 'Hold a relaxed, neutral expression' : `Perform: ${displayName(prompt.label)}`;
        $('multi-cue-detail').textContent = `Round ${prompt.round} · ${((prompt.duration_ms - prompt.elapsed_ms) / 1000).toFixed(1)} s remaining · prompted label only`;
        $('multi-progress').style.width = `${100 * elapsed / run.duration_ms}%`;
      }
    }
    if (live && lastFrameTime !== null && timestamp - lastFrameTime > config.temporal.maxGapMs) {
      tracker.reset(timestamp, 'camera_stalled'); blinkTracker.reset(); lastDetection = detectExpressions(null, profile, { ...config, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds });
      lastFrameTime = null; render(lastDetection, timestamp);
    }
    controls();
  }
  function processFrame(blendshapes, timestamp) {
    tick(timestamp);
    lastFrameTime = timestamp;
    const frozen=collectionHooks?.bundle();
    const detection = detectExpressions(blendshapes, frozen?.profile??profile, { ...(frozen?.config??config), mode:frozen?.mode??$('multi-mode').value, adaptiveThresholds:frozen?.thresholds??adaptive.thresholds });
    lastDetection = detection;
    // A guided session owns the stream while active: no live reaction events are produced during it.
    const guidedActive = guided.processFrame(detection.raw_blendshapes, timestamp);
    if (guidedActive && !wasGuided) tracker.reset(timestamp, 'guided_session');
    wasGuided = guidedActive;
    const blink = blinkTracker.update(detection.raw_blendshapes, timestamp);
    lastBlink = blink;
    if (!guidedActive) for (const b of blink.events) blinkEvents.push({ ...b, recording_id: run?.id ?? null, reaction_eligible: false });
    if (calibration) calibration.samples.push({ timestamp, blendshapes: detection.raw_blendshapes });
    if (suppressUntilNeutral && EXPRESSION_IDS.every(id=>detection.expressions[id].detected===false)) suppressUntilNeutral=false;
    if (!calibration && !guidedActive && !suppressUntilNeutral) addEvents(tracker.update(detection, timestamp, { blink_suppressed: blink.suppressed }), detection, timestamp);
    const scoreFrame={ timestamp, raw:detection.raw_blendshapes, expressions:detection.expressions,
      smoothed_scores:null, smoothing:'none_in_multi_expression_pipeline', valid:EXPRESSION_IDS.every(id=>Number.isFinite(detection.expressions[id].score)),
      blink:{active:blink.active,suppressed:blink.suppressed}, profile_id:profile?.profile_id??null,version:adaptive.version,mode:detection.mode,
      states:Object.fromEntries(Object.entries(tracker.states).map(([id,s])=>[id,{status:s.status,active_event:s.active_event?.id??null}])),suppression:{evaluation:Boolean(run),calibration:Boolean(calibration),guided:guidedActive,threshold_transition:suppressUntilNeutral,emotion_collection:Boolean(collectionHooks?.busy())},events:events.filter(e=>(e.last_detection_timestamp??e.timestamp)>=timestamp-5000||(e.ended_at??0)>=timestamp-5000) };
    adaptive.history.push(scoreFrame); collectionHooks?.frame(scoreFrame);
    const prompt = run ? promptAt(run.protocol, timestamp - run.started_at) : null;
    if (run && prompt) {
      const fixed = detectExpressions(blendshapes, profile, { ...config, mode: 'fixed' });
      const personal = detectExpressions(blendshapes, profile, { ...config, mode: 'personalized' });
      run.frames.push({ timestamp, elapsed_ms: timestamp - run.started_at, recording_id: run.id,
        segment_index: prompt.index, segment_elapsed_ms: prompt.elapsed_ms, prompted_label: prompt.label,
        label_source: 'prompted_proxy', manually_verified_expression: null,
        transition_excluded: prompt.elapsed_ms < run.config.experiment.transitionMs,
        face_present: Boolean(blendshapes && Object.keys(detection.raw_blendshapes).length),
        threshold_mode: detection.mode, calibration_method: detection.calibration_method, blink_active: blink.active, blink_suppressed: blink.suppressed, raw_blendshapes: detection.raw_blendshapes, expressions: detection.expressions,
        fixed_expressions: fixed.expressions, personalized_expressions: personal.expressions, initial_expressions:detectExpressions(blendshapes,profile,{...config,mode:'adaptive',adaptiveThresholds:adaptive.original}).expressions, adaptive_expressions: detectExpressions(blendshapes,profile,{...config,mode:'adaptive',adaptiveThresholds:adaptive.thresholds}).expressions, calibration_version:adaptive.version,
        active_event_ids: Object.values(tracker.states).map(s => s.active_event?.id).filter(Boolean) });
      if (run.frames.length >= config.experiment.maxFrames) finishRun('frame_limit_reached', timestamp);
    }
    if (timestamp - lastRender >= 120) render(detection, timestamp);
  }
  function renderEvaluation() {
    const recording = selectedRecording(); $('multi-csv-export').disabled = !recording?.frames.length;
    if (!recording) return;
    const metrics = evaluateFrames(recording.frames, { transitionMs: recording.config.experiment.transitionMs });
    $('multi-evaluation').innerHTML = `<p>${recording.frames.length} recorded frames · ${recording.status} · ${recording.mode} thresholds. ${metrics.excluded_frames} excluded before scoring (${metrics.exclusions.transition} transition, ${metrics.exclusions.missing_face} no-face). ${metrics.frames_with_any_uncertain_prediction} further frames have at least one uncertain prediction; exclusions for each expression are below.</p><p class="note">Against prompted labels only. Binary confusion matrices allow simultaneous detections. TN/FP/FN/TP are counts, not emotional correctness.</p><div class="tablewrap"><table class="multi-metrics"><thead><tr><th>Expression</th><th>Precision</th><th>Recall</th><th>TN</th><th>FP</th><th>FN</th><th>TP</th><th>Uncertain excluded</th></tr></thead><tbody>${LABELS.map(id => {
      const m = metrics.per_expression[id]; return `<tr><td>${displayName(id)}</td><td>${percent(m.precision)}</td><td>${percent(m.recall)}</td><td>${m.tn}</td><td>${m.fp}</td><td>${m.fn}</td><td>${m.tp}</td><td>${m.excluded_uncertain}</td></tr>`;
    }).join('')}</tbody></table></div>`;
    comparison(recording);
  }
  function comparison(recording) {
    const table=document.createElement('table');
    for(const [label,key] of [['Fixed','fixed_expressions'],['Initial personalized','initial_expressions'],['Adaptive personalized','adaptive_expressions']]) {
      const metrics=evaluateFrames(recording.frames,{transitionMs:recording.config.experiment.transitionMs,predictionKey:key});
      const row=document.createElement('tr');const name=document.createElement('th');name.textContent=label;row.append(name);
      for(const id of EXPRESSION_IDS){const cell=document.createElement('td');const m=metrics.per_expression[id];cell.textContent=`${displayName(id)}: precision ${percent(m.precision)}, recall ${percent(m.recall)}`;row.append(cell);}table.append(row);
    }
    const title=document.createElement('p');title.textContent='Calibration comparison on this subsequent prompted recording. These frames are excluded from threshold training; cue labels remain approximate.';
    $('multi-evaluation').append(title,table);
  }
  function exportData() {
    return clone({ schema_version: 1, session_id: sessionId, exported_at: epoch(), source: 'mediapipe',
      timestamp_unit: 'unix_epoch_milliseconds', score_semantics: 'unitless_model_coefficients_not_emotion_probabilities',
      label_warning: 'Prompts are proxy expression labels. Reaction self-reports do not verify expression labels.',
      adaptive: adaptive.exportData(), config, calibration_profile: profile, calibration_attempts: calibrations,
      recordings: recordings.map(recording => ({ ...recording, metrics: Object.fromEntries(['expressions', 'fixed_expressions', 'personalized_expressions', 'initial_expressions', 'adaptive_expressions'].map(predictionKey => [predictionKey, evaluateFrames(recording.frames, { transitionMs: recording.config.experiment.transitionMs, predictionKey })])) })),
      guided: guided.exportData(), blink_events: blinkEvents, blink_config: config.blink, active_profile_id: profile?.profile_id ?? null,
      events, llm_contexts: events.map(e => generateLLMContext(e, e.user_feedback)) });
  }
  function download(name, content, type) {
    const url = URL.createObjectURL(new Blob([content], { type })), anchor = document.createElement('a');
    anchor.href = url; anchor.download = name; document.body.append(anchor); anchor.click(); anchor.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  $('multi-calibrate').addEventListener('click', () => {
    if (!live || busy() || legacyBusy()) return;
    tracker.reset(epoch(), 'calibration_started'); calibration = { start: epoch(), samples: [] }; controls();
  });
  $('multi-clear-cal').addEventListener('click', () => {
    if (busy()) return; guided.clearActive();
    $('multi-cal-status').textContent = 'Active profile cleared. Saved profiles remain selectable in the guided calibration panel; previous attempts remain in JSON exports.';
    render(detectExpressions(lastDetection.raw_blendshapes, profile, { ...config, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds }), epoch());
  });
  function updateSettings() {
    const persistence = Number($('multi-persistence').value), cooldown = Number($('multi-cooldown').value);
    if (!Number.isInteger(persistence) || persistence < 1 || persistence > 30 || !Number.isFinite(cooldown) || cooldown < 0 || cooldown > 30000) {
      $('multi-persistence').value = config.temporal.persistenceFrames; $('multi-cooldown').value = config.temporal.cooldownMs; return;
    }
    config = configure({ ...config, temporal: { ...config.temporal, persistenceFrames: persistence, cooldownMs: cooldown } });
    rebuildTracker(); render(detectExpressions(lastDetection.raw_blendshapes, profile, { ...config, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds }), epoch());
  }
  for (const id of ['multi-mode', 'multi-persistence', 'multi-cooldown']) $(id).addEventListener('change', updateSettings);
  $('multi-feedback-enabled').addEventListener('change', () => { $('multi-feedback').hidden = !$('multi-feedback-enabled').checked; refreshFeedback(); });
  $('multi-feedback-event').addEventListener('change', refreshFeedback);
  $('multi-note').addEventListener('input', () => {
    const event = selectedEvent(); if (event) noteDrafts.set(event.id, $('multi-note').value);
  });
  $('multi-events').addEventListener('click', e => {
    const button = e.target.closest('[data-review-event]'); if (!button) return;
    $('multi-feedback-event').value = button.dataset.reviewEvent;
    $('multi-feedback-enabled').checked = true; $('multi-feedback').hidden = false;
    refreshFeedback(); $('multi-feedback-event').focus();
    $('multi-feedback').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });
  $('multi-feedback-actions').querySelectorAll('button').forEach(button => button.addEventListener('click', () => {
    const event = selectedEvent(); if (!event) return;
    const feedback = createExpressionFeedback(event, button.dataset.feedback, epoch(), $('multi-note').value);
    event.expression_feedback = feedback; event.feedback_history.push(feedback); refreshFeedback();
  }));
  $('multi-run').addEventListener('click', () => {
    if (!live || busy() || legacyBusy()) return;
    try {
      const segmentMs = Number($('multi-seconds').value) * 1000, transitionMs = Number($('multi-transition').value);
      if (!Number.isFinite(transitionMs) || transitionMs < 0 || transitionMs >= segmentMs) throw new Error('Transition exclusion must be shorter than each cue.');
      const selected = [...root.querySelectorAll('[name="multi-label"]:checked')].map(el => el.value);
      const protocol = buildProtocol(selected, Number($('multi-rounds').value), segmentMs);
      config = configure({ ...config, experiment: { ...config.experiment, segmentMs, transitionMs } });
      rebuildTracker();
      run = { id: `${sessionId}-recording-${recordings.length + 1}`, started_at: epoch() + config.experiment.countdownMs,
        status: 'recording', duration_ms: protocol.length * segmentMs, protocol, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds,
        config: clone(config), calibration_profile: clone(profile), frames: [] };
      recordings.push(run);
      if (recordings.length === 1) $('multi-session').replaceChildren();
      const option = document.createElement('option'); option.value = run.id; option.textContent = `Recording ${recordings.length} · ${run.mode}`;
      $('multi-session').append(option); $('multi-session').value = run.id;
      $('multi-progress').style.width = '0%'; $('multi-evaluation').textContent = 'Recording in progress. Follow the cues.'; controls();
    } catch (error) { $('multi-cue-detail').textContent = error.message; }
  });
  $('multi-stop').addEventListener('click', () => finishRun('cancelled', epoch()));
  $('multi-session').addEventListener('change', renderEvaluation);
  $('multi-json-export').addEventListener('click', () => download(`${sessionId}.json`, JSON.stringify(exportData(), null, 2), 'application/json'));
  $('multi-csv-export').addEventListener('click', () => { const recording = selectedRecording(); if (recording) download(`${recording.id}-frames.csv`, framesToCSV(recording.frames), 'text/csv;charset=utf-8'); });
  $('multi-events-export').addEventListener('click', () => download(`${sessionId}-events.csv`, toCSV(events.map(event => ({ ...event, llm_context: generateLLMContext(event, event.user_feedback) }))), 'text/csv;charset=utf-8'));
  refreshFeedback(); render(lastDetection, epoch());
  return { processFrame, tick, isBusy: busy, exportData, adaptive,
    setCollectionHooks(hooks){collectionHooks=hooks;},
    resetEvents(){rebuildTracker();},
    getCalibrationBundle(){ const g=guided.exportData();return {profile:clone(profile),version:adaptive.version,mode:$('multi-mode').value==='fixed'?'trial':$('multi-mode').value,thresholds:clone(adaptive.thresholds),config:clone(config),recordings:g.sessions.filter(s=>s.kind!=='test'&&profile?.trial?.session_ids?.includes(s.summary.id))}; },
    reviewAdaptive() { return adaptive.propose(config); },
    applyAdaptive(type='apply') { if(busy())return false; if(!adaptive.commit(type))return false; $('multi-mode').value='adaptive'; suppressUntilNeutral=true; rebuildTracker(); lastDetection=detectExpressions(lastDetection.raw_blendshapes,profile,{...config,mode:'adaptive',adaptiveThresholds:adaptive.thresholds});render(lastDetection,epoch()); return true; },
    getLiveState() {
      return { live, busy: busy(), mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds, profile_id: profile?.profile_id ?? null,
        profile_name: profile?.name ?? null, calibration_version:adaptive.version, quality: lastDetection.quality,
        expressions: Object.fromEntries(Object.entries(lastDetection.expressions).map(([id, x]) => [id, { score: x.score, threshold: x.threshold, detected: x.detected }])),
        // Retain ended events for temporal inference; use their original calibration identity.
        events: events.filter(e => e.timestamp >= epoch() - 10000).map(e => ({ ...e,
          profile_id: e.profile_id ?? profile?.profile_id ?? null, calibration_version: e.calibration_version ?? adaptive.version })) };
    },
    setCameraLive(value) {
      live = value; if(!value)collectionHooks?.cameraStopped(epoch());
      guided.setCameraLive(value);
      if (!value) {
        blinkTracker.reset();
        finishRun('camera_stopped', epoch());
        if (calibration) { calibration = null; $('multi-cal-status').textContent = 'Calibration cancelled when the camera stopped. Retry for a complete five-second sample.'; }
        tracker.reset(epoch(), 'camera_stopped'); lastFrameTime = null;
        lastDetection = detectExpressions(null, profile, { ...config, mode: $('multi-mode').value, adaptiveThresholds: adaptive.thresholds }); render(lastDetection, epoch());
      }
      controls();
    },
  };
}
