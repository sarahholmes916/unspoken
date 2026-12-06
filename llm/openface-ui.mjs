import { OpenFaceClient, FrameBuffer, compareLabels, summarizeFrames, toRows } from '../openface/client.mjs';
import { toCSV } from '../multi-expression/experiments.mjs';
const CUES = ['', 'Neutral', 'Confused', 'Pleased', 'Surprised', 'Frustrated'];
const fmt = (x, d = 2) => Number.isFinite(x) ? x.toFixed(d) : '—';
// Optional OpenFace panel. MediaPipe stays the continuous tracker; this only analyzes a few buffered frames on an event / manual request.
export function mountOpenFace(host, { getLive, getTurn = () => null, onResult = () => {}, client = new OpenFaceClient(), video = () => document.getElementById('video') }) {
  const box = document.createElement('details'); box.open = true; box.id = 'of-panel';
  box.innerHTML = `<summary>OpenFace 3.0 pretrained analysis (optional, local service)</summary>
  <p>Comparison only: the personalized network still proposes emotions and every adaptation needs your confirmation. OpenFace uses its own emotion vocabulary (Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger, Contempt) and different inputs (face images, not MediaPipe coefficients). Frames stay in memory, are sent only to 127.0.0.1, and are never saved or exported.</p>
  <div class="multi-settings"><label>Cooldown (s)<input id="of-cooldown" type="number" min="0" max="600" value="5"></label><label>Camera angle<input id="of-angle" value="angle2" maxlength="20"></label><label>Prompted cue (evaluation)<select id="of-cue">${CUES.map(c => `<option>${c}</option>`).join('')}</select></label></div>
  <div class="controls"><button id="of-now">Analyze now with OpenFace</button><button id="of-json">Export numeric JSON</button><button id="of-csv">Export numeric CSV</button><button id="of-clear">Clear records</button></div>
  <p id="of-status" role="status">OpenFace service: not checked.</p><div id="of-result" style="max-height:260px;overflow:auto"></div>`;
  host.append(box);
  const $ = id => box.querySelector('#' + id), buffer = new FrameBuffer(), records = [], byEvent = new Map(), canvas = document.createElement('canvas');
  let active = false, timer = null;
  function capture() { const v = video(); if (!v?.videoWidth) return null; const w = Math.min(480, v.videoWidth); canvas.width = w; canvas.height = Math.round(w * v.videoHeight / v.videoWidth); canvas.getContext('2d').drawImage(v, 0, 0, canvas.width, canvas.height); return canvas.toDataURL('image/jpeg', .85); }
  function setActive(on) { active = on; clearInterval(timer); if (on) { client.checkHealth().then(status); timer = setInterval(() => { const f = capture(); if (f) buffer.push(f); }, 400); } else buffer.clear(); }
  function status() { const h = client.health; $('of-status').textContent = h.ready ? `OpenFace service ready · ${h.device}${h.gpu ? ' · ' + h.gpu : ''} · torch ${h.torch} · weights loaded ${h.weights_loads}×` : `OpenFace service unavailable (${h.reason ?? 'not ready'}). MediaPipe features are unaffected.`; }
  function render() {
    const r = records.at(-1); if (!r) { $('of-result').textContent = ''; return; }
    const aus = Object.entries(r.action_units ?? {}).map(([k, v]) => `${k}: ${fmt(v)}`).join('\n'), sc = Object.entries(r.emotion_scores ?? {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ');
    $('of-result').innerHTML = ''; const pre = document.createElement('pre');
    pre.textContent = `Trigger: ${r.trigger} · status: ${r.status}${r.device ? ' · ' + r.device : ''}\nPersonalized NN (${r.nn_model_id ?? 'none'}): ${r.nn_emotion ?? 'not available'}${r.nn_abstained ? ' (abstained: ' + r.nn_abstain_reason + ')' : ''} · confidence ${fmt(r.nn_confidence)}\nOpenFace native emotion: ${r.openface_emotion ?? '—'} (votes ${JSON.stringify(r.openface_votes ?? {})}) · scores: ${sc || '—'}\nComparison: ${r.relation}${r.mapping ? ' · ' + r.mapping : ''}\nLatency — MediaPipe NN ${fmt(r.nn_latency_ms)} ms · OpenFace ${fmt(r.openface_latency_ms, 1)} ms · round trip ${fmt(r.openface_round_trip_ms, 1)} ms (independent providers)\nOpenFace action units (raw model outputs, not calibrated):\n${aus || '—'}`;
    $('of-result').append(pre);
  }
  function finish(rec, res) {
    rec.stale_turn = rec.turn_id !== getTurn();
    if (!res.ok) { Object.assign(rec, { status: res.reason }); records.push(rec); onResult({ ...rec }); render(); status(); return; }
    const summary = summarizeFrames(res.results), statuses = res.results.map(x => x.status);
    Object.assign(rec, { status: summary ? (statuses.includes('multiple_faces') ? 'ok_multiple_faces' : 'ok') : statuses[0] ?? 'no_result', device: res.device, openface_latency_ms: res.total_latency_ms, openface_round_trip_ms: res.round_trip_ms,
      openface_emotion: summary?.emotion, openface_votes: summary?.votes, openface_frames_used: summary?.frames_used, emotion_scores: summary?.emotion_scores, action_units: summary?.action_units, frame_statuses: statuses });
    rec.stale_turn = rec.turn_id !== getTurn(); records.push(rec); onResult({ ...rec }); recompare(rec); render(); status();
  }
  function recompare(rec) { Object.assign(rec, compareLabels(rec.nn_abstained ? null : rec.nn_emotion, rec.openface_emotion)); if (rec.nn_abstained && rec.openface_emotion) rec.relation = 'nn_abstained'; }
  const base = (trigger, extra = {}) => { const live = getLive(); return { timestamp: Date.now(), turn_id: getTurn(), trigger, camera_angle: $('of-angle').value, prompted_emotion: $('of-cue').value || null, tracking_quality: live?.quality ?? null, ...extra }; };
  async function run(rec, frames, force) { client.cooldownMs = Math.max(0, Number($('of-cooldown').value) || 0) * 1000; const res = await client.analyze(frames, { force }); if (res.ok || !['busy', 'cooldown'].includes(res.reason)) { buffer.consume(frames); finish(rec, res); } return res; }
  $('of-now').onclick = async () => {
    const frames = []; for (let i = 0; i < 3; i++) { const f = capture(); if (f) frames.push({ timestamp: Date.now(), dataUrl: f }); await new Promise(r => setTimeout(r, 300)); }
    await run(base('user_request'), frames, true);
  };
  $('of-json').onclick = () => save('json'); $('of-csv').onclick = () => save('csv'); $('of-clear').onclick = () => { records.length = 0; byEvent.clear(); render(); };
  function save(type) {
    const blob = new Blob([type === 'json' ? JSON.stringify({ schema: 'unspoken.openface_comparison', note: 'Numeric predictions and metadata only; no images.', records }, null, 1) : toCSV(toRows(records))], { type: type === 'json' ? 'application/json' : 'text/csv' });
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `unspoken-openface.${type}` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return {
    setActive, records, client, buffer,
    // Called for each new MediaPipe event; asynchronous and non-blocking (not awaited by callers).
    triggerEvent(event, trigger = 'mediapipe_event') {
      if (!active || byEvent.has(event.id)) return; const rec = base(trigger, { event_id: event.id, turn_id: event.turn_id ?? getTurn(), event_expression: event.expression }); byEvent.set(event.id, rec); while (byEvent.size > 200) byEvent.delete(byEvent.keys().next().value);
      const frames = buffer.select((event.detection_start_time ?? Date.now()) - 1000, Date.now(), 3);
      void run(rec, frames, false).then(res => { if (!res.ok && ['busy', 'cooldown', 'no_frames'].includes(res.reason)) { rec.status = res.reason; onResult({ ...rec }); } }).catch(error => { rec.status='error'; rec.error=error.message; onResult({ ...rec }); });
    },
    // The NN prediction usually completes after the event; attach it to the matching OpenFace record.
    attachNN(eventId, prediction, modelLabel) {
      const rec = byEvent.get(eventId); if (!rec || !prediction || prediction.pending) return;
      Object.assign(rec, { nn_model_id: prediction.model_id ?? modelLabel, nn_emotion: prediction.emotion ?? null, nn_confidence: prediction.confidence ?? null, nn_abstained: Boolean(prediction.abstained), nn_abstain_reason: prediction.reason ?? null, nn_latency_ms: prediction.latency_ms ?? null });
      if (rec.openface_emotion) { recompare(rec); render(); }
    },
  };
}
