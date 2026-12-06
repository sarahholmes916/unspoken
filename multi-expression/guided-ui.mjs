import { EXPRESSION_IDS, GUIDED_EXPRESSIONS, SUPPLEMENTAL_IDS, EXPRESSIONS, configure } from './config.mjs';
import { buildGuidedSchedule, createGuidedSession, guidedName } from './guided.mjs';
import { buildTrialProfile, exportProfile, importProfile } from './calibration.mjs';
import { evaluateRecording, METHODS } from './evaluation.mjs';
import { toCSV } from './experiments.mjs';

const fmt = v => v === null || v === undefined ? '—' : Number(v).toFixed(3);
const pct = v => v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`;
const STATUS_TEXT = { complete: 'Complete', provisional: 'Provisional (neutral baseline in use)', pending: 'Pending' };
const KIND_LABEL = { calibration: 'guided calibration', recalibration: 'recalibration', test: 'independent test' };

// Guided calibration + independent test panel. All data stays in this tab until the user exports it.
export function mountGuidedCalibration(root, { isLive = () => false, otherBusy = () => false, getConfig = () => configure(), getModelInfo = () => null,
  onProfileChange = () => {}, epoch = () => performance.timeOrigin + performance.now() } = {}) {
  root.innerHTML = `
    <h2>06b / Guided expression calibration</h2>
    <p class="help">Two stages. <b>A:</b> hold a relaxed neutral face for 10 seconds. <b>B:</b> three trials each of normal blinking, squint, smile, raised eyebrows, brow furrow and mouth opening (hold 2 seconds), with short rests. Learning thresholds from both neutral and intentional examples separates your resting range from your expressions. Nothing is recorded until you press <b>Start</b>; data stays in this tab until you export it.</p>
    <div class="multi-settings">
      <label>Active calibration profile<select id="g-profile"><option value="">No saved profile</option></select></label>
      <label>Import profile (JSON)<input id="g-import" type="file" accept=".json,application/json"></label>
    </div>
    <div class="controls"><button class="primary" id="g-start" disabled title="Neutral, blink, squint, smile, raised eyebrows, brow furrow, mouth opening, frowning, lip pressing and eye widening in one run">Start guided calibration (all expressions)</button><label>Camera angle for the 3 extra expressions<select id="g-angle"><option value="angle2">Camera Angle 2</option><option value="angle1">Camera Angle 1</option></select></label><button id="g-pause" disabled>Pause</button><button id="g-restart" disabled>Restart</button><button id="g-cancel" disabled>Cancel</button></div>
    <div class="guide"><strong id="g-cue">Ready for guided calibration</strong><small id="g-detail">Start the webcam, then press Start. A 3-second countdown precedes recording.</small><div class="progress multi-progress"><div id="g-progress"></div></div></div>
    <div class="status" id="g-status" aria-live="polite">No guided calibration yet. New calibrations are saved as new profiles; existing profiles are never overwritten.</div>
    <div class="multi-settings">
      <label>Recalibrate one expression<select id="g-recal-expr">${EXPRESSION_IDS.map(id => `<option value="${id}">${EXPRESSIONS[id].name}</option>`).join('')}</select></label>
      <button id="g-recal" disabled>Recalibrate selected expression</button>
    </div>
    <p class="note">Recalibration collects new trials for that expression only (squint also repeats blink trials, which serve as its negative examples), reuses the active profile's neutral statistics, and saves a new derived profile.</p>
    <div class="tablewrap"><table><thead><tr><th>Expression</th><th>Fixed</th><th>Neutral threshold</th><th>Trial-calibrated threshold</th><th>Calibration status</th></tr></thead><tbody id="g-compare"></tbody></table></div>
    <div class="subline" id="g-blink-status">Blink detection: not calibrated (default heuristics).</div>
    <hr style="border:0;border-top:1px solid #e5edf1;margin:22px 0">
    <h3>Test calibration (independent trials)</h3>
    <p class="help">Records a new set of guided trials that were not used to choose thresholds, then replays that single recording through the fixed, neutral-only and trial-based detectors. Labels are prompts, not verified ground truth. Results on calibration data are never presented as test accuracy.</p>
    <div class="controls"><button id="g-test" disabled>Start independent test</button></div>
    <div class="multi-settings"><label>Show details for<select id="g-test-select"><option value="">No test results</option></select></label><label>Method details<select id="g-method-select">${METHODS.map(m => `<option value="${m.key}"${m.key === 'trial_based' ? ' selected' : ''}>${m.label}</option>`).join('')}</select></label></div>
    <div id="g-test-results" class="multi-empty">No test recordings yet.</div>
    <div class="export"><button id="g-export-profile" disabled>Export active profile JSON</button><button id="g-export-cal" disabled>Download last calibration frames CSV</button><button id="g-export-test" disabled>Download selected test frames CSV</button><button id="g-export-test-json" disabled>Download selected test results JSON</button></div>`;

  const $ = id => root.querySelector(`#${id}`);
  const profiles = [], sessions = [], tests = [];
  let activeId = null, current = null, lastCue = '', finalized = new Set();

  const active = () => profiles.find(p => p.profile.profile_id === activeId)?.profile ?? null;
  const isActive = () => Boolean(current?.session.active);
  const busy = () => isActive();
  function download(name, content, type) {
    const url = URL.createObjectURL(new Blob([content], { type })), a = document.createElement('a');
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  const say = text => { $('g-status').textContent = text; };
  const framesCsv = frames => toCSV(frames.map(({ raw_blendshapes, ...rest }) => ({ ...rest, ...Object.fromEntries(Object.entries(raw_blendshapes).map(([k, v]) => [`raw_${k}`, v])) })));

  function renderProfiles() {
    const select = $('g-profile'); select.replaceChildren();
    if (!profiles.length) { const o = document.createElement('option'); o.value = ''; o.textContent = 'No saved profile'; select.append(o); }
    for (const { profile, label } of profiles) {
      const o = document.createElement('option'); o.value = profile.profile_id; o.textContent = `${profile.name ?? profile.profile_id} · ${label}`; select.append(o);
    }
    select.value = activeId ?? '';
    if (activeId === null && profiles.length) select.selectedIndex = -1;
  }
  function renderCompare() {
    const body = $('g-compare'); body.replaceChildren();
    const profile = active(), cfg = getConfig();
    for (const id of EXPRESSION_IDS) {
      const neutral = profile?.expressions?.[id], trial = profile?.trial?.expressions?.[id];
      const cells = [EXPRESSIONS[id].name, fmt(cfg.fixedThresholds[id]), neutral?.valid ? fmt(neutral.threshold) : profile ? 'unreliable' : '—',
        trial?.threshold != null ? fmt(trial.threshold) : '—', profile?.trial ? STATUS_TEXT[trial?.status] ?? 'Pending' : profile ? 'Pending (no trial calibration)' : 'Pending'];
      const row = document.createElement('tr');
      for (const text of cells) { const c = document.createElement('td'); c.textContent = text; row.append(c); }
      body.append(row);
    }
    const blink = profile?.trial?.blink;
    $('g-blink-status').textContent = blink && blink.status !== 'pending'
      ? `Blink detection (separate from expressions): ${STATUS_TEXT[blink.status]} · onset ${fmt(blink.config?.onsetThreshold)}, offset ${fmt(blink.config?.offsetThreshold)} · blinks found in ${blink.trials_with_blink}/${blink.trials} blink trials. Blink duration limits (100–400 ms) are unvalidated heuristics.`
      : 'Blink detection (separate from expressions): not calibrated; default heuristics (100–400 ms) are active.';
  }
  function setActive(id) {
    activeId = id || null; renderProfiles(); renderCompare(); refresh();
    onProfileChange(active());
  }
  function addProfile(profile, label = 'saved') {
    const ids = profiles.map(p => p.profile.profile_id);
    if (!profile.profile_id) profile.profile_id = `profile-${Math.round(epoch())}`;
    let id = profile.profile_id, n = 1; while (ids.includes(id)) id = `${profile.profile_id}-${n++}`;
    profile.profile_id = id; profile.name = String(profile.name ?? `Profile ${profiles.length + 1}`).slice(0, 80);
    profiles.push({ profile, label }); setActive(id); return profile;
  }
  function refresh() {
    const live = isLive(), idle = !busy() && !otherBusy();
    $('g-start').disabled = !(live && idle);
    $('g-pause').disabled = !isActive(); $('g-pause').textContent = current?.session.state === 'paused' ? 'Resume' : 'Pause';
    $('g-restart').disabled = !isActive(); $('g-cancel').disabled = !isActive();
    $('g-recal').disabled = !(live && idle && active()?.valid);
    $('g-test').disabled = !(live && idle);
    $('g-profile').disabled = busy() || otherBusy(); $('g-import').disabled = busy() || otherBusy(); $('g-recal-expr').disabled = busy();
    $('g-export-profile').disabled = !active();
    $('g-export-cal').disabled = !sessions.some(s => s.kind !== 'test' && s.session.frames.length);
    const selected = tests.find(t => t.result.session_id === $('g-test-select').value);
    $('g-export-test').disabled = !selected; $('g-export-test-json').disabled = !selected;
  }
  function begin(kind, scheduleOptions = {}, meta = {}) {
    if (!isLive() || busy() || otherBusy()) return;
    try {
      const g = getConfig().guided, schedule = buildGuidedSchedule({ ...g, ...scheduleOptions });
      const id = `${kind}-${Math.round(epoch())}`, session = createGuidedSession(schedule, { id, purpose: kind === 'test' ? 'test' : 'calibration', countdownMs: g.countdownMs });
      const profileAtStart = active();
      current = { kind, session, meta: { ...meta, scheduleOptions, parent_profile_id: profileAtStart?.profile_id ?? null, expressions: schedule.expressions }, profileAtStart };
      sessions.push(current); lastCue = '';
      session.start(epoch());
      say(`${KIND_LABEL[kind]} started. Recording begins after the countdown. Pause, Restart or Cancel at any time.`);
    } catch (error) { say(`Could not start: ${error.message}`); }
    refresh();
  }
  function finalize() {
    const c = current; if (!c || finalized.has(c.session.id)) return; finalized.add(c.session.id);
    const frames = c.session.frames, summary = c.session.summary(), cfg = getConfig();
    try {
      if (c.kind === 'test') {
        const result = evaluateRecording(frames, c.profileAtStart, { config: cfg, session: summary });
        tests.push({ result, kind: 'test', session_id: c.session.id });
        const o = document.createElement('option'); o.value = c.session.id; o.textContent = `Test ${tests.length} · profile ${c.profileAtStart?.name ?? 'none'}`;
        if (tests.length === 1) $('g-test-select').replaceChildren(); $('g-test-select').append(o); $('g-test-select').value = c.session.id;
        renderTest(); say(result.independent_test ? 'Independent test complete. Compare methods below (prompted labels are approximate).' : 'Test finished, but it is NOT independent of calibration data.');
      } else {
        const parent = c.kind === 'recalibration' ? c.profileAtStart : null;
        if (c.kind === 'recalibration' && !parent) throw new Error('No active profile to recalibrate');
        const now = Math.round(epoch());
        const profile = buildTrialProfile({ frames, session: summary, expressions: c.meta.expressions.filter(e => !SUPPLEMENTAL_IDS.includes(e)), config: cfg, modelInfo: getModelInfo(), parent, id: `profile-${now}`,
          name: c.kind === 'recalibration' ? `${parent.name} + ${c.meta.expressions.filter(e => e !== 'blink' || c.meta.expressions.length === 1).map(guidedName).join('/')} recalibrated` : `Guided calibration ${new Date(now).toLocaleString()}`, now });
        addProfile(profile, c.kind === 'recalibration' ? 'derived' : 'guided');
        // One run feeds both calibrations: the same frames go to the supplemental (frowning/lip pressing/eye widening) panel.
        if (c.meta.combined) root.dispatchEvent(new CustomEvent('guided-frames', { bubbles: true, detail: { frames, angle: c.meta.angle } }));
        const q = profile.trial.quality;
        say(`${c.kind === 'recalibration' ? 'Recalibration' : 'Guided calibration'} saved as a new profile (${q.overall}). Complete: ${q.complete.length}/5 expressions${q.provisional.length ? `; provisional: ${q.provisional.map(id => EXPRESSIONS[id].name).join(', ')} (neutral baseline kept)` : ''}${profile.valid ? '' : '; neutral calibration is unreliable, so neutral-only thresholds stay uncertain'}. Choose “Trial-based calibration” in the threshold mode to use it.`);
      }
    } catch (error) { say(`Finished, but processing failed: ${error.message}`); }
    refresh();
  }
  function cue(d) {
    let strong, detail;
    if (!d || d.state === 'idle') return;
    if (d.state === 'paused') { strong = 'Paused'; detail = 'Resume repeats the interrupted step so trials are never stitched across a pause.'; }
    else if (d.state === 'complete') { strong = 'Complete'; detail = 'Data retained for export.'; }
    else if (d.state === 'cancelled') { strong = 'Cancelled'; detail = 'No profile was created. The partial recording remains in the JSON export, flagged as cancelled.'; }
    else if (d.stage === 'countdown') { strong = `Starting in ${Math.ceil(d.countdown_s)}…`; detail = d.instruction; }
    else {
      const what = d.phase === 'neutral' ? 'Relax: neutral face' : d.phase === 'rest' ? `Relax (next: ${d.expression_name})` : d.phase === 'ready' ? `Get ready: ${d.expression_name}` : `${d.expression_name}: HOLD`;
      strong = `${d.stage} · ${what}${d.trial ? ` · Trial ${d.trial} of ${d.trials}` : ''}`;
      detail = `${d.instruction} · ${d.remaining_s.toFixed(1)} s left · ${d.next}`;
    }
    const key = strong + detail; if (key !== lastCue) { $('g-cue').textContent = strong; $('g-detail').textContent = detail; lastCue = key; }
    $('g-progress').style.width = `${Math.round(100 * (d.progress ?? 0))}%`;
  }
  function table(headers, rows) {
    return `<div class="tablewrap"><table class="multi-metrics"><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  function matrix(m, rowsLabel) {
    return table([rowsLabel, ...m.columns.map(c => c.replaceAll('_', ' '))], m.rows.map((r, i) => [r.replaceAll('_', ' '), ...m.values[i]]));
  }
  function renderTest() {
    const entry = tests.find(t => t.result.session_id === $('g-test-select').value), out = $('g-test-results');
    if (!entry) { out.className = 'multi-empty'; out.textContent = 'No test recordings yet.'; refresh(); return; }
    const r = entry.result, key = $('g-method-select').value, m = r.methods[key];
    const macro = method => { const v = EXPRESSION_IDS.map(id => method.frame_level.trimmed[id].f1).filter(x => x !== null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    const summary = METHODS.map(x => { const e = r.methods[x.key]; return e.available ? [x.label, pct(macro(e)), pct(e.trial_level.expression_trial_accuracy), pct(e.trial_level.rest_window_clean_rate), e.event_count, e.blink_event_count] : [x.label, 'unavailable', '—', '—', '—', '—']; });
    let html = `<p class="note"><b>${r.independent_test ? 'Independent test' : 'NOT an independent test'}</b> · ${r.total_frames} frames · profile ${r.profile_id ? 'used' : 'none'} · ${r.warning}</p>`
      + table(['Method', 'Mean F1 (frame, trimmed)', 'Expression trial accuracy', 'Clean rest windows', 'Expression events', 'Blink events'], summary);
    if (m?.available) {
      const fl = m.frame_level;
      html += `<h3>${m.label}: frame-level (transition frames removed; untrimmed F1 kept alongside)</h3>`
        + table(['Expression', 'Precision', 'Recall', 'F1', 'FP rate', 'FP rate (rest)', 'Untrimmed F1', 'Removed: transition / ready / no-face / uncertain'],
          EXPRESSION_IDS.map(id => { const t = fl.trimmed[id], u = fl.untrimmed[id], x = t.removed_frames; return [EXPRESSIONS[id].name, pct(t.precision), pct(t.recall), pct(t.f1), pct(t.false_positive_rate), pct(t.false_positive_rate_neutral_and_rest), pct(u.f1), `${x.transition} / ${x.ready_phase} / ${x.missing_face} / ${x.uncertain}`]; }));
      const tl = m.trial_level;
      html += `<h3>${m.label}: trial-level</h3>` + table(['Prompt', 'Trials', 'Correct', 'Accuracy', 'Median latency (ms)', 'Other-expression events'],
        Object.entries(tl.per_prompt).map(([id, p]) => [id === 'blink' ? 'Normal blinking' : guidedName(id), p.trials, p.correct, pct(p.trial_accuracy), p.median_latency_ms === null ? '—' : Math.round(p.median_latency_ms), p.other_expression_events]));
      html += '<h3>Expression confusion (multi-label, trials)</h3>' + matrix(tl.expression_confusion, 'Prompt \\ events')
        + '<h3>Blink versus squint (trials)</h3>' + matrix(tl.blink_vs_squint, 'Prompt')
        + '<p class="note">Latency = first detection start minus hold start, so it includes your own reaction time. Rest windows contain natural blinks, which are not counted as errors. Frames from other expressions’ holds count as negatives, so genuine co-activation appears as false positives.</p>';
    } else html += `<p class="note">${m?.label ?? 'This method'} is unavailable for the profile that was active during this test.</p>`;
    out.className = ''; out.innerHTML = html; refresh();
  }

  // ---- events -----------------------------------------------------------------------------------------------
  $('g-start').addEventListener('click', () => begin('calibration', { expressions: [...GUIDED_EXPRESSIONS, ...SUPPLEMENTAL_IDS] }, { combined: true, angle: $('g-angle').value }));
  $('g-test').addEventListener('click', () => begin('test', { neutralMs: 5000 }, {}));
  $('g-recal').addEventListener('click', () => {
    const id = $('g-recal-expr').value, expressions = id === 'squint' ? ['blink', 'squint'] : [id];
    begin('recalibration', { neutralMs: 0, expressions }, { recalibrated: id });
  });
  $('g-pause').addEventListener('click', () => { const s = current?.session; if (!s?.active) return; if (s.state === 'paused') { s.resume(epoch()); say('Resumed from the start of the interrupted step.'); } else { s.pause(epoch()); say('Paused. Nothing is being recorded.'); } lastCue = ''; cue(s.describe(epoch())); refresh(); });
  $('g-cancel').addEventListener('click', () => { if (isActive()) { current.session.cancel(epoch(), 'user'); say('Cancelled. No profile was created.'); cue(current.session.describe(epoch())); refresh(); } });
  $('g-restart').addEventListener('click', () => {
    if (!isActive()) return;
    const { kind, meta } = current; current.session.cancel(epoch(), 'restarted'); begin(kind, meta.scheduleOptions, meta);
  });
  $('g-profile').addEventListener('change', () => setActive($('g-profile').value));
  $('g-import').addEventListener('change', async event => {
    const file = event.target.files?.[0]; event.target.value = ''; if (!file) return;
    try {
      const profile = importProfile(await file.text(), { existingIds: profiles.map(p => p.profile.profile_id), now: Math.round(epoch()) });
      addProfile(profile, 'imported'); say(`Imported “${profile.name}” as a new profile. Existing profiles were not changed.`);
    } catch (error) { say(`Import failed: ${error.message}`); }
  });
  $('g-export-profile').addEventListener('click', () => { const p = active(); if (p) download(`${p.profile_id}.json`, exportProfile(p, Math.round(epoch())), 'application/json'); });
  $('g-export-cal').addEventListener('click', () => { const s = [...sessions].reverse().find(x => x.kind !== 'test' && x.session.frames.length); if (s) download(`${s.session.id}-frames.csv`, framesCsv(s.session.frames), 'text/csv;charset=utf-8'); });
  $('g-test-select').addEventListener('change', renderTest);
  $('g-method-select').addEventListener('change', renderTest);
  $('g-export-test').addEventListener('click', () => { const s = sessions.find(x => x.session.id === $('g-test-select').value); if (s) download(`${s.session.id}-frames.csv`, framesCsv(s.session.frames), 'text/csv;charset=utf-8'); });
  $('g-export-test-json').addEventListener('click', () => { const t = tests.find(x => x.session_id === $('g-test-select').value); if (t) download(`${t.session_id}-results.json`, JSON.stringify(t.result, null, 2), 'application/json'); });
  renderProfiles(); renderCompare(); refresh();

  return {
    // Returns true while a guided session owns the frame stream (dashboard must not emit live reaction events).
    processFrame(rawBlendshapes, timestamp) {
      if (!isActive()) return false;
      current.session.addFrame(timestamp, rawBlendshapes);
      return true;
    },
    tick(timestamp) {
      if (!current) return false;
      const d = current.session.tick(timestamp);
      cue(d);
      if (current.session.state === 'complete') finalize();
      return isActive();
    },
    isBusy: busy,
    refresh,
    setCameraLive(value) {
      if (!value && isActive()) { current.session.cancel(epoch(), 'camera_stopped'); say('Camera stopped: the guided session was cancelled and no profile was created.'); cue(current.session.describe(epoch())); }
      refresh();
    },
    addProfile, getActive: active,
    clearActive() { setActive(null); },
    exportData() {
      return JSON.parse(JSON.stringify({ profiles: profiles.map(p => ({ label: p.label, ...p.profile })), active_profile_id: activeId,
        sessions: sessions.map(s => ({ kind: s.kind, meta: s.meta, summary: s.session.summary(), frames: s.session.frames })),
        test_results: tests.map(t => t.result), guided_expressions: GUIDED_EXPRESSIONS,
        label_warning: 'Prompted labels are proxies, not manually verified ground truth.' }));
    },
  };
}
