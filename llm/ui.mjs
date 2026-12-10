import { EventEvidence } from './evidence.mjs';
import { validateModel, inferEvent } from '../emotion/inference.mjs';
import { mountOpenFace } from './openface-ui.mjs';
import { LiveSupplemental } from '../emotion/live-supplemental.mjs';
import { interactionRows } from './export.mjs';
import { mountAdaptive } from './adaptive-ui.mjs';
import { MODELS, installedModels, streamChat } from './ollama.mjs';
import { InteractionController, mappings } from './controller.mjs';
import { toCSV } from '../multi-expression/experiments.mjs';
const names = { brow_furrow: 'Brow furrow', raised_eyebrows: 'Raised eyebrows', squint: 'Eye squint', smile: 'Smile', mouth_opening: 'Mouth opening' };
const el = (tag, text) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; return e; };
export function mountLLM(root, detector) {
  root.innerHTML = `<h2>Interaction</h2><p>Chat with a model on this computer. Facial movements are uncertain signals; they do not establish emotion.</p>
  <div class="multi-settings"><label>Local model<select id="llm-model">${MODELS.map(m => `<option>${m}</option>`).join('')}</select></label>
  <label>Emotion inference<select id="llm-inference"><option value="rule">Rule-based inference</option><option value="nn_engineered" disabled>Engineered neural network (48 features)</option><option value="nn_native" disabled>Native neural network (312 features)</option><option value="nn_combined" disabled>Combined neural network (360 features)</option><option value="learned" disabled>Custom model loaded from file</option><option value="openface">OpenFace pretrained analysis (comparison only; rule-based proposes)</option><option value="hybrid">Hybrid: MediaPipe native NN + OpenFace comparison</option></select></label><label>Load trained model<input id="llm-model-file" type="file" accept=".json"></label><span id="llm-classifier-status" role="status">No trained classifier loaded.</span><label id="llm-thinking-setting">Thinking level<select id="llm-thinking-level"><option value="low">Low</option><option value="medium">Medium</option><option value="high" selected>High</option></select></label>
  <label>Facial feedback<select id="llm-mode"><option value="auto" selected>Enabled — timing handled automatically</option><option value="none">Disabled — record feedback only</option></select></label></div>
  <div class="multi-settings"><label><input id="llm-feedback-aware" type="checkbox"> Feedback-aware display experiment</label><label>Display words per second (0 = unrestricted)<input id="llm-display-rate" type="number" min="0" max="100" value="0"></label></div>
  <p>Backend generation is always unrestricted. Optional display pacing only reveals received text more slowly; it does not extend reasoning. Late confirmations can revise a completed response.</p>
  <div class="controls"><button id="llm-connect">Check installed models</button><button id="llm-disable">Disable facial adaptation</button></div>
  <p id="llm-connection" role="status">Checking local Ollama…</p>
  <div class="llm-layout"><div><div id="llm-history" style="max-height:55vh;overflow-y:auto;padding-right:.5rem"></div>
  <div id="llm-offer" class="status" hidden><span id="llm-offer-text"></span><blockquote id="llm-reaction-context" hidden></blockquote><div class="controls"><button id="llm-accept">Yes</button><button id="llm-reject">No</button></div></div>
  <form id="llm-form"><label for="llm-input">Your message</label><textarea id="llm-input" rows="4" required placeholder="Explain how backpropagation works."></textarea><div class="controls"><button class="primary" id="llm-send">Send</button><button type="button" id="llm-stop">Stop generation</button></div></form>
  </div><aside><div id="llm-adaptive"></div><h3>Shared webcam and detector</h3><div id="llm-camera-slot"></div><details id="llm-guided-details" open><summary>Guided calibration (required before facial events are detected)</summary><div id="llm-guided-slot"></div><div id="llm-supp-slot"></div></details><p id="llm-live"></p><p id="llm-prediction" role="status">Emotion inference: rule-based. No prediction yet.</p><div id="llm-thresholds"></div><p>Change threshold mode in part 8; calibrate in part 6. The same camera and tracker serve both tabs.</p></aside></div>
  <details><summary>Facial-feedback safeguards and mappings</summary>
  <label><input type="checkbox" id="llm-auto"> Separate experimental expression-only workflow: automatically interrupt without emotion confirmation</label>
  <div class="multi-settings"><label>Minimum duration (ms)<input id="llm-duration" type="number" min="500" value="500"></label><label>Cooldown (seconds)<input id="llm-cooldown" type="number" min="0" value="0"></label><label>Minimum score margin above threshold<input id="llm-confidence" type="number" min="0" max="1" step="0.01" value="0.05"></label><label>Post-response window (seconds)<input id="llm-window" type="number" min="1" value="15"></label></div>
  <p>Repeated confirmed adaptations are allowed. Cooldowns are disabled by default. No interruption before the first token, during typing, or for blink-overlapping or uncertain detections. Confidence is a score-margin heuristic, not an emotion probability.</p>
  <div id="llm-mappings">${Object.entries(mappings).map(([id, r]) => `<label>${names[id]}<select data-rule="${id}"><option value="adapt" ${r.action === 'adapt' ? 'selected' : ''}>Adapt (confirmation unless experimental mode)</option><option value="offer" ${r.action === 'offer' ? 'selected' : ''}>Always ask first</option><option value="log" ${r.action === 'log' ? 'selected' : ''}>Log only</option><option value="off">Disable trigger</option></select><input data-instruction="${id}" aria-label="${names[id]} adaptation instruction" value="${r.instruction}"></label>`).join('')}</div></details>
  <details><summary>Simulated facial events (testing only)</summary><p>These are labelled synthetic in exports and excluded from the live comparison.</p><select id="llm-sim-expression">${Object.entries(names).map(([id, name]) => `<option value="${id}">${name}</option>`).join('')}</select><button id="llm-simulate">Simulate sustained event</button></details>
  <h3>Session comparison</h3><p>Measured in this tab only. No accuracy claim is made. Synthetic turns are excluded.</p><div id="llm-summary"></div><h3>Timing measurements (milliseconds)</h3><pre id="llm-timing">No measurements yet.</pre>
  <div class="controls"><button id="llm-json">Export interaction JSON</button><button id="llm-csv">Export interaction CSV</button></div>
  <details><summary>Event log</summary><pre id="llm-log" style="max-height:240px;overflow:auto"></pre></details>`;
  const $ = id => root.querySelector(`#${id}`);
  let installed = [], live = {}, cards = new Map(), emotionModel=null; const bundledModels={}; const inferredEvents=new Map(); const evidence=new EventEvidence();
  const controller = new InteractionController({ stream: streamChat, changed: render, getCalibration:()=>{const x=detector.getLiveState();return {mode:x.mode,profile_id:x.profile_id,version:x.calibration_version,thresholds:x.expressions};}, feedback:(pending,yes)=>{const item=detector.adaptive?.confirm(pending.event,pending.emotion,yes,Date.now(),pending.scoreSegment);if(item){item.turn_id=controller.turn?.id??null;item.label_source=item.synthetic?'simulated_confirmation':'natural_user_confirmation';item.prediction=pending.event.emotion_prediction??null;}} });
  const adaptiveUI=mountAdaptive($('llm-adaptive'),detector,controller);
  const camera = document.getElementById('camera').closest('section');
  const home = document.createComment('webcam home'); camera.before(home);
  // The existing guided-calibration panel is moved (not copied) here so its state and webcam wiring are unchanged; the independent-test part is hidden.
  const guidedRoot = document.getElementById('multi-guided-root'), guidedHome = guidedRoot?.parentNode, guidedNext = guidedRoot?.nextSibling;
  function trimGuided(on) {
    const hr = guidedRoot?.querySelector('hr'); if (!hr) return;
    for (let n = hr; n && !n.classList?.contains('export'); n = n.nextElementSibling) n.hidden = on;
  }
  // Supplemental calibration (frowning, lip pressing, eye widening) is moved the same way.
  const suppRoot = document.getElementById('ec-supplemental'), suppHome = suppRoot?.parentNode, suppNext = suppRoot?.nextSibling;
  function show(on) {
    if (on) $('llm-camera-slot').append(camera); else home.after(camera);
    if (suppRoot && suppHome) { if (on) $('llm-supp-slot').append(suppRoot); else suppHome.insertBefore(suppRoot, suppNext); }
    if (guidedRoot && guidedHome) { if (on) { $('llm-guided-slot').append(guidedRoot); trimGuided(true); } else { guidedHome.insertBefore(guidedRoot, guidedNext); trimGuided(false); } }
  }
  async function connect() {
    try { installed = await installedModels(); if (!installed.includes($('llm-model').value)) $('llm-model').value = MODELS.find(m => installed.includes(m)) ?? MODELS[0]; availability(); }
    catch (e) { installed = []; $('llm-connection').textContent = `Cannot reach local Ollama: ${e.message}. Start Ollama and check the launch instructions in LLM_SETUP.md.`; }
    render();
  }
  function availability() {
    const model = $('llm-model').value;
    $('llm-connection').textContent = installed.includes(model) ? `${model} installed · localhost:11434 · no cloud API` : `${model} is not installed. In PowerShell run: ollama pull ${model}. No automatic downloads.`;
    render();
  }
  function render() {
    $('llm-send').disabled = controller.busy || !installed.includes($('llm-model').value);
    $('llm-model').disabled = controller.busy; $('llm-stop').disabled = !controller.busy && !controller.displayTimer;
    $('llm-mode').disabled = controller.busy;
    $('llm-thinking-setting').hidden = $('llm-model').value !== 'gpt-oss:20b';
    $('llm-thinking-level').disabled = controller.busy;
    $('llm-offer').hidden = !controller.pending;
    if(controller.pending && !controller.pending.scoreSegment)controller.pending.scoreSegment=detector.adaptive?.history.snapshot(Date.now());
    if (controller.pending?.stage==='revision') $('llm-offer-text').textContent = 'Would you like a revised response addressing the text visible when your reaction began?';
    else if (controller.pending) $('llm-offer-text').textContent = detector.adaptive?.mappings[controller.pending.emotion]?.question ?? 'Does this reflect how you feel?';
    $('llm-reaction-context').hidden=controller.pending?.stage!=='revision';
    $('llm-reaction-context').textContent=controller.pending?.reaction_context?.answer_window || 'No answer passage was visible or available when the reaction began.';
    for (const turn of controller.turns) {
      let card = cards.get(turn.id);
      if (!card) { card = el('article'); card.className = 'llm-turn'; card.append(el('h3', `You · ${turn.model}`), el('p', turn.prompt)); cards.set(turn.id, card); $('llm-history').append(card); }
      for (const [index, gen] of turn.generations.entries()) {
        let node = card.querySelector(`[data-generation="${index}"]`);
        if (!node) {
          node = el('section'); node.dataset.generation = index;
          node.append(el('h4'));
          const archive = el('details'); archive.className = 'llm-archive'; archive.append(el('summary', 'Interrupted generation / original answer'));
          const output = el('div'); output.className = 'llm-output';
          const thinking = el('details'); thinking.open = true; thinking.className = 'llm-thinking'; thinking.append(el('summary', 'Thinking · model-generated reasoning text'), el('p', 'This is generated text, not a verified explanation of internal computation.'), el('pre'));
          output.append(thinking, el('h4', 'Final Answer'), el('pre')); node.append(archive, output, el('p')); card.append(node);
        }
        const archived = index < turn.generations.length - 1 || gen.display_status === 'stopped' || ['interrupted', 'stopped'].includes(gen.status);
        const archive = node.querySelector('.llm-archive'), output = node.querySelector('.llm-output');
        archive.hidden = !archived;
        if (archived && output.parentElement !== archive) archive.append(output);
        node.querySelector('h4').textContent = `${gen.adapted ? 'Adapted answer' : 'Original answer'} · ${gen.status}`;
        const thinking = node.querySelector('.llm-thinking'); thinking.hidden = !(archived ? gen.thinking : gen.display_thinking); thinking.querySelector('pre').textContent = archived ? gen.thinking : gen.display_thinking;
        output.querySelector(':scope > pre').textContent = archived ? gen.content : gen.display_content;
        node.lastElementChild.textContent = gen.error ?? (gen.latency_ms !== undefined ? `Response latency: ${(gen.latency_ms / 1000).toFixed(2)} seconds` : gen.status === 'initializing' ? 'Loading model / waiting for first token…' : '');
      }
      if (turn.adaptations && !card.querySelector('.llm-rating')) {
        const rating = el('div'); rating.className = 'llm-rating'; rating.append(el('span', 'Was this adaptation unnecessary? '));
        for (const [label, value] of [['Yes', true], ['No', false]]) { const b = el('button', label); b.onclick = () => { turn.unnecessary = value; controller.log('user_rating', { rated_turn_id: turn.id, unnecessary: value }); }; rating.append(b); }
        rating.append(el('span')); card.append(rating);
      }
      const rating = card.querySelector('.llm-rating'); if (rating) rating.lastElementChild.textContent = turn.unnecessary === null ? ' Not rated' : ` Saved: ${turn.unnecessary ? 'Yes' : 'No'}`;
    }
    const table = el('table'); const head = el('tr'); for (const name of ['Mode', 'Turns', 'Adaptations', 'Unnecessary (rated)', 'Mean completed latency']) head.append(el('th', name)); table.append(head);
    for (const mode of ['auto', 'none', 'post', 'mid']) {
      const turns = controller.turns.filter(t => t.mode === mode && !t.simulated), completed = turns.filter(t => t.total_latency_ms !== undefined);
      const row = el('tr'); for (const v of [mode, turns.length, turns.reduce((a, t) => a + t.adaptations, 0), `${turns.filter(t => t.unnecessary === true).length} / ${turns.filter(t => t.unnecessary !== null).length}`, completed.length ? `${(completed.reduce((a, t) => a + t.total_latency_ms, 0) / completed.length / 1000).toFixed(2)} s` : 'No data']) row.append(el('td', String(v))); table.append(row);
    }
    $('llm-summary').replaceChildren(table);
    $('llm-timing').textContent = JSON.stringify({ backend: controller.turn?.generations.at(-1)?.backend_status ?? null, display: controller.turn?.generations.at(-1)?.display_status ?? null, backend_duration_ms: controller.turn?.generations.at(-1)?.backend_duration_ms ?? null, available_interruption_window_ms: controller.turn?.generations.at(-1)?.available_interruption_window_ms ?? null, ...(controller.pending?.timing ?? controller.lastTiming ?? {}), openface_event_id: controller.logs.filter(x=>x.type==='openface_result' && x.turn_id===controller.turn?.id).at(-1)?.event_id ?? null, openface_inference_ms: controller.logs.filter(x=>x.type==='openface_result' && x.turn_id===controller.turn?.id).at(-1)?.openface_latency_ms ?? null }, null, 2);
    $('llm-log').textContent = controller.logs.slice(-40).map(x => JSON.stringify(x)).join('\n');
  }
  $('llm-model-file').onchange=async()=>{try{const f=$('llm-model-file').files[0];if(!f)return;emotionModel=validateModel(JSON.parse(await f.text()));inferredEvents.clear();$('llm-inference').querySelector('[value=learned]').disabled=false;$('llm-classifier-status').textContent=`Loaded ${emotionModel.model_id}${emotionModel.synthetic?' ? SYNTHETIC TEST MODEL ? not participant evidence':''}`;}catch(e){$('llm-classifier-status').textContent=e.message;}};
  // OpenFace modes never propose emotions: 'openface' keeps rule-based proposals, 'hybrid' proposes with the personalized native NN.
  const effective=()=>{const v=$('llm-inference').value;return v==='openface'?'rule':v==='hybrid'?(bundledModels.nn_native?'nn_native':'rule'):v;};
  const activeModel=()=>{const v=effective();return v==='learned'?emotionModel:bundledModels[v]??null;};
  const liveSupp=new LiveSupplemental();let suppActive=[];document.addEventListener('supplemental-thresholds',e=>liveSupp.setThresholds(e.detail.thresholds,e.detail.angle));
  const openface=mountOpenFace(root.querySelector('aside'),{getLive:()=>live,getTurn:()=>controller.turn?.id??null,onResult:rec=>controller.log('openface_result',rec)});
  const LABELS={openface:'OpenFace (rule-based proposals)',hybrid:'Hybrid (native NN + OpenFace)',rule:'Rule-based',nn_engineered:'Engineered NN',nn_native:'Native NN',nn_combined:'Combined NN',learned:'Custom model'};
  $('llm-inference').onchange=()=>{controller.reject('inference_changed');inferredEvents.clear();controller.settings.inference=effective();openface.setActive(['openface','hybrid'].includes($('llm-inference').value));controller.settings.classifier_id=activeModel()?.model_id??'rule_based';$('llm-prediction').textContent=`Emotion inference: ${LABELS[$('llm-inference').value]}. No prediction yet.`;};
  // Bundled classifiers (trained offline, parity-tested). Missing files simply leave the options disabled.
  (async()=>{try{const manifest=await (await fetch(new URL('../emotion/models/manifest.json',import.meta.url))).json();for(const m of manifest.models){try{bundledModels[m.id]=validateModel(await (await fetch(new URL('../emotion/models/'+m.file,import.meta.url))).json());$('llm-inference').querySelector(`[value=${m.id}]`).disabled=false;}catch(e){console.warn('Classifier unavailable',m.id,e.message);}}if(!emotionModel)$('llm-classifier-status').textContent=`Bundled classifiers loaded: ${Object.keys(bundledModels).join(', ')||'none'}. Facial inference is an uncertain signal and always needs confirmation.`;}catch(e){console.warn('No bundled classifiers',e.message);}})();
  const showPrediction=(p,v)=>{document.dispatchEvent(new CustomEvent('unwritten-prediction',{detail:{kind:'nn',provider:v,label:LABELS[v],prediction:p}}));$('llm-prediction').textContent=p.pending?`${LABELS[v]}: collecting temporal evidence…`:`${LABELS[v]} · predicted ${p.emotion??'—'}${p.abstained?` (abstained: ${p.reason})`:''} · confidence ${Number.isFinite(p.confidence)?(p.confidence*100).toFixed(0)+'% (uncalibrated softmax score)':'n/a'} · latency ${Number.isFinite(p.latency_ms)?p.latency_ms.toFixed(2)+' ms total; extraction '+(p.feature_extraction_ms??0).toFixed(2)+' ms; NN '+(p.nn_compute_ms??0).toFixed(2)+' ms; activation to prediction '+(p.detector_to_classifier_ms??0)+' ms':'n/a'} · ${p.model_id??'rule table'}`;};
  $('llm-feedback-aware').onchange=()=>{controller.settings.feedbackAware=$('llm-feedback-aware').checked;};
  $('llm-display-rate').onchange=()=>{const v=Number($('llm-display-rate').value);controller.settings.displayWordsPerSecond=Number.isFinite(v)?Math.max(0,Math.min(100,v)):0;};
  $('llm-connect').onclick = connect; $('llm-model').onchange = availability;
  $('llm-thinking-level').onchange = () => { controller.settings.thinkingLevel = $('llm-thinking-level').value; };
  $('llm-mode').onchange = () => { controller.settings.mode = $('llm-mode').value; if (controller.pending) controller.reject('mode_changed'); };
  $('llm-disable').onclick = () => { $('llm-mode').value = 'none'; controller.disable(); };
  $('llm-auto').onchange = () => { controller.settings.automatic = $('llm-auto').checked; };
  for (const [id, key, multiplier, min, max] of [['llm-duration','minMs',1,500,60000], ['llm-cooldown','cooldownMs',1000,0,3600], ['llm-confidence','minMargin',1,0,1], ['llm-window','postWindowMs',1000,1,300]]) $(id).onchange = () => {
    const value = Number($(id).value); if (Number.isFinite(value) && value >= min && value <= max) controller.settings[key] = value * multiplier; else $(id).value = controller.settings[key] / multiplier;
  };
  root.querySelectorAll('[data-rule]').forEach(input => input.onchange = () => { controller.settings.mappings[input.dataset.rule].action = input.value; });
  root.querySelectorAll('[data-instruction]').forEach(input => input.onchange = () => { controller.settings.mappings[input.dataset.instruction].instruction = input.value.slice(0, 1000); });
  $('llm-input').oninput = () => { controller.typingUntil = Date.now() + 1500; };
  $('llm-form').onsubmit = e => { e.preventDefault(); if (controller.busy || !installed.includes($('llm-model').value)) return; const prompt = $('llm-input').value; $('llm-input').value = ''; controller.typingUntil = 0; void controller.send(prompt, $('llm-model').value, { mode: live.mode, profile_id: live.profile_id, profile_name: live.profile_name, version:live.calibration_version, thresholds: live.expressions }); };
  $('llm-stop').onclick = () => { if (controller.pending) controller.reject('manual_stop'); void controller.stop(); };
  $('llm-accept').onclick = () => void controller.accept(); $('llm-reject').onclick = () => controller.reject();
  $('llm-simulate').onclick = () => {
    // Simulation creates a new onset, then waits the configured persistence interval.
    const start = Date.now(), expression = $('llm-sim-expression').value, duration = controller.settings.minMs;
    setTimeout(() => controller.observe({ id: `simulation-${start}`, expression, timestamp: Date.now(), detection_start_time: start, duration_ms: duration, confidence: { margin: .2, level: 'high' }, tracking_quality: 'usable', overlaps_blink: false, source: 'simulation' }), duration);
  };
  function download(type) {
    const data = { event_lifecycle:[...controller.events.values()].map(r=>({event_id:r.event.id,turn_id:r.turn_id,state:r.state,reason:r.reason,initial_confidence:r.event.initial_confidence,peak_confidence:r.event.peak_confidence,final_confidence:r.event.final_confidence})), adaptive:detector.adaptive?.exportData(), schema_version: 3, exported_at: Date.now(), turns: controller.turns, events: controller.logs };
    // CSV carries all generation/event fields as JSON cells as well as key comparison columns.
    const rows = interactionRows(data);
    const blob = new Blob([type === 'json' ? JSON.stringify(data, null, 2) : toCSV(rows)], { type: type === 'json' ? 'application/json' : 'text/csv' });
    const url = URL.createObjectURL(blob), a = el('a'); a.href = url; a.download = `unspoken-interactions.${type}`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  $('llm-json').onclick = () => download('json'); $('llm-csv').onclick = () => download('csv');
  setInterval(() => {
    live = detector.getLiveState(); adaptiveUI.refresh();
    $('llm-live').textContent = `${live.live ? 'Camera on' : 'Camera off — chat still works'} · ${live.mode} · Profile: ${live.profile_name ?? 'none'}`;
    $('llm-thresholds').textContent = Object.entries(live.expressions).map(([id, e]) => `${names[id] ?? id}: ${e.detected ? 'detected' : 'inactive / uncertain'}, score ${e.score?.toFixed(3) ?? '—'}, threshold ${e.threshold?.toFixed(3) ?? '—'}`).join('\n');
    // Like the tracker's own active events, supplemental events stay listed until they end (the tracker mutates them in place).
    if (!live.busy && !root.hidden && liveSupp.ready) suppActive.push(...liveSupp.process(detector.adaptive?.history.snapshot(Date.now()) ?? []));
    suppActive = suppActive.filter(e => Date.now()-e.timestamp<10000); const suppEvents = suppActive;
    controller.reconsider();
    const retained = evidence.update([...live.events, ...suppEvents], detector.adaptive?.history.snapshot(Date.now()) ?? [], controller.turn, Date.now());
    if (!live.busy && !root.hidden) for (const retainedEvent of retained) {
      const event = retainedEvent.event;
      const selected=effective(),model=activeModel();openface.triggerEvent(event);
      if(selected!=='rule'&&model){
        let prediction=inferredEvents.get(event.id);
        if(!prediction){prediction=inferEvent(model,event,retainedEvent.frames,detector.adaptive.profile);if(!prediction.pending){prediction.predicted_at=Date.now();prediction.detector_to_classifier_ms=prediction.predicted_at-event.timestamp;}showPrediction(prediction,selected);openface.attachNN(event.id,prediction,selected);if(prediction.pending){controller.observe({...event,classifier_pending:true});continue;}prediction.predicted_at=Date.now();prediction.detector_to_classifier_ms=prediction.predicted_at-event.timestamp;inferredEvents.set(event.id,prediction);while(inferredEvents.size>200)inferredEvents.delete(inferredEvents.keys().next().value);controller.log('emotion_prediction',{event_id:event.id,...prediction});}
        if(prediction.abstained){controller.observe({...event,classifier_pending:false,classifier_abstained:true,emotion_prediction:prediction});continue;}
        controller.observe({...event,classifier_pending:false,classifier_abstained:false,inferred_emotion:prediction.emotion,emotion_prediction:prediction});
      }else{const t0=performance.now();controller.observe(event);document.dispatchEvent(new CustomEvent('unwritten-prediction',{detail:{kind:'rule',provider:'rule',label:'Rule-based',expression:event.expression,emotion:controller.settings.emotionMappings[event.expression]??null,margin:event.confidence?.margin}}));$('llm-prediction').textContent=`Rule-based · ${event.expression} → ${controller.settings.emotionMappings[event.expression]??'unmapped'} · score margin ${Number.isFinite(event.confidence?.margin)?event.confidence.margin.toFixed(3):'n/a'} (heuristic, not a probability) · latency ${(performance.now()-t0).toFixed(2)} ms`;}
    }
  }, 150);
  window.addEventListener('pagehide', () => void controller.stop());
  void connect(); return { show, controller, getLive:()=>live, supp:liveSupp, openface };
}
