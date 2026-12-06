import { EXPRESSION_IDS, configure } from './config.mjs';
import { detectExpressions } from './detection.mjs';
import { createEventTracker } from './events.mjs';
import { createBlinkTracker } from './blink.mjs';

export const METHODS = Object.freeze([
  { key: 'fixed', mode: 'fixed', label: 'Fixed thresholds' },
  { key: 'neutral_only', mode: 'personalized', label: 'Neutral-only calibration' },
  { key: 'trial_based', mode: 'trial', label: 'Trial-based calibration' },
]);
const PROMPTS = ['neutral', 'blink', ...EXPRESSION_IDS];
const median = values => { if (!values.length) return null; const s = [...values].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

// Replays recorded frames through the same detection, blink and event code used live. Frames must be time-ordered.
export function replayDetectors(frames, profile, mode, config = {}) {
  const cfg = configure(config);
  const learned = mode === 'trial' ? profile?.trial?.blink?.config : null;
  const blinkCfg = learned ? { ...cfg, blink: { ...cfg.blink, ...learned } } : cfg;
  const tracker = createEventTracker(cfg, `replay-${mode}`), blinkTracker = createBlinkTracker(blinkCfg, `replay-${mode}`);
  const predictions = [], events = [], blinkEvents = [];
  for (const f of frames) {
    const raw = f.face_present ? f.raw_blendshapes : null;
    const detection = detectExpressions(raw, profile, { ...cfg, mode });
    const blink = blinkTracker.update(raw, f.timestamp);
    blinkEvents.push(...blink.events);
    events.push(...tracker.update(detection, f.timestamp, { blink_suppressed: blink.suppressed }));
    predictions.push(detection);
  }
  return { predictions, events, blinkEvents };
}
const prf = (tp, fp, fn, tn) => {
  const precision = tp + fp ? tp / (tp + fp) : null, recall = tp + fn ? tp / (tp + fn) : null;
  return { tp, fp, fn, tn, precision, recall, f1: precision !== null && recall !== null && precision + recall ? 2 * precision * recall / (precision + recall) : null, false_positive_rate: fp + tn ? fp / (fp + tn) : null,
    confusion_matrix: { rows: ['prompt_absent', 'prompt_present'], columns: ['predicted_absent', 'predicted_present'], values: [[tn, fp], [fn, tp]] } };
};
function frameLevel(frames, predictions, id, { trimmed, onsetGraceMs, transitionMs }) {
  let tp = 0, fp = 0, fn = 0, tn = 0, restFp = 0, restN = 0;
  const removed = { missing_face: 0, transition: 0, ready_phase: 0, uncertain: 0 };
  frames.forEach((f, i) => {
    if (!f.face_present) { removed.missing_face++; return; }
    let positive = f.phase === 'hold' && f.prompted_label === id;
    if (trimmed) {
      if (positive && f.segment_elapsed_ms < onsetGraceMs) { removed.transition++; return; }
      if (f.phase === 'ready') { removed.ready_phase++; return; }
      if (f.phase === 'rest' && f.segment_elapsed_ms < transitionMs) { removed.transition++; return; }
    }
    const detected = predictions[i].expressions[id].detected;
    if (detected === null) { removed.uncertain++; return; }
    const quiet = f.phase === 'neutral' || f.phase === 'rest';
    if (quiet) { restN++; if (detected) restFp++; }
    if (positive) detected ? tp++ : fn++; else detected ? fp++ : tn++;
  });
  return { ...prf(tp, fp, fn, tn), removed_frames: removed, false_positive_rate_neutral_and_rest: restN ? restFp / restN : null, evaluated_frames: tp + fp + fn + tn };
}
function windowsOf(frames, transitionMs) {
  const map = new Map();
  for (const f of frames) {
    const kind = f.phase === 'hold' ? f.prompted_label : (f.phase === 'rest' || f.phase === 'neutral') ? 'neutral' : null;
    if (!kind) continue;
    const key = f.trial_id, w = map.get(key) ?? { trial_id: key, prompt: kind, start: f.timestamp, end: f.timestamp, round: f.trial };
    w.end = f.timestamp; map.set(key, w);
  }
  return [...map.values()].map(w => w.prompt === 'neutral' ? { ...w, start: w.start + transitionMs } : w).filter(w => w.end > w.start);
}
function trialLevel(frames, events, blinkEvents, transitionMs) {
  const windows = windowsOf(frames, transitionMs), rows = Object.fromEntries(PROMPTS.map(p => [p, { trials: 0, detected: 0, latencies_ms: [], other_expression_events: 0 }]));
  const matrix = Object.fromEntries(PROMPTS.map(p => [p, Object.fromEntries([...PROMPTS.slice(1), 'none'].map(k => [k, 0]))]));
  const perTrial = [];
  for (const w of windows) {
    const inWindow = events.filter(e => e.timestamp >= w.start && e.timestamp <= w.end);
    const blinks = blinkEvents.filter(e => e.category === 'blink' && e.end_time >= w.start && e.end_time <= w.end);
    const present = new Set(inWindow.map(e => e.expression)); if (blinks.length) present.add('blink');
    const row = rows[w.prompt]; row.trials++;
    for (const k of present) matrix[w.prompt][k]++;
    if (!present.size) matrix[w.prompt].none++;
    let latency = null, hit = false;
    if (w.prompt !== 'neutral') {
      hit = present.has(w.prompt);
      if (hit) { const own = w.prompt === 'blink' ? blinks : inWindow.filter(e => e.expression === w.prompt); latency = Math.max(0, Math.min(...own.map(e => w.prompt === 'blink' ? e.start_time : e.detection_start_time)) - w.start); row.latencies_ms.push(latency); row.detected++; }
      row.other_expression_events += [...present].filter(k => k !== w.prompt && k !== 'blink').length;
    } else { row.detected += present.size ? 0 : 1; row.other_expression_events += [...present].filter(k => k !== 'blink').length; }
    perTrial.push({ trial_id: w.trial_id, prompt: w.prompt, detected_own: w.prompt === 'neutral' ? !([...present].some(k => k !== 'blink')) : hit, events_present: [...present], latency_ms: latency });
  }
  const summary = Object.fromEntries(PROMPTS.map(p => { const r = rows[p]; return [p, { trials: r.trials, correct: r.detected, trial_accuracy: r.trials ? r.detected / r.trials : null,
    median_latency_ms: median(r.latencies_ms), latencies_ms: r.latencies_ms, other_expression_events: r.other_expression_events,
    meaning: p === 'neutral' ? 'correct = no expression event in the rest window (natural blinks are not errors)' : 'correct = an event of this category during the hold window' }]; }));
  const squintBlink = Object.fromEntries(['blink', 'squint'].map(p => [p, { blink_only: 0, squint_only: 0, both: 0, neither: 0 }]));
  for (const t of perTrial) if (t.prompt === 'blink' || t.prompt === 'squint') {
    const b = t.events_present.includes('blink'), s = t.events_present.includes('squint');
    squintBlink[t.prompt][b && s ? 'both' : b ? 'blink_only' : s ? 'squint_only' : 'neither']++;
  }
  const scored = perTrial.filter(t => t.prompt !== 'neutral'), neutralT = perTrial.filter(t => t.prompt === 'neutral');
  return { per_prompt: summary, per_trial: perTrial, expression_confusion: { rows: PROMPTS, columns: [...PROMPTS.slice(1), 'none'], values: PROMPTS.map(p => PROMPTS.slice(1).concat('none').map(k => matrix[p][k])),
    note: 'Multi-label: each cell counts trials in which that category had an event (simultaneous expressions can fill several cells).' },
    blink_vs_squint: { rows: ['blink', 'squint'], columns: ['blink_only', 'squint_only', 'both', 'neither'], values: ['blink', 'squint'].map(p => ['blink_only', 'squint_only', 'both', 'neither'].map(k => squintBlink[p][k])) },
    expression_trial_accuracy: scored.length ? scored.filter(t => t.detected_own).length / scored.length : null, rest_window_clean_rate: neutralT.length ? neutralT.filter(t => t.detected_own).length / neutralT.length : null };
}
export function evaluateRecording(frames, profile, { config = {}, session = null, methods = METHODS } = {}) {
  const cfg = configure(config), g = cfg.guided, ordered = [...frames].sort((a, b) => a.timestamp - b.timestamp);
  const opts = { onsetGraceMs: g.onsetGraceMs, transitionMs: g.transitionMs };
  const used = profile?.trial?.session_ids ?? [];
  const independent = Boolean(session && session.purpose === 'test' && !used.includes(session.id));
  const out = {};
  for (const m of methods) {
    const available = m.mode === 'fixed' || (m.mode === 'personalized' && Boolean(profile?.valid)) || (m.mode === 'trial' && Boolean(profile?.trial));
    if (!available) { out[m.key] = { label: m.label, available: false }; continue; }
    const r = replayDetectors(ordered, profile, m.mode, cfg);
    out[m.key] = { label: m.label, available: true, mode: m.mode,
      frame_level: { trimmed: Object.fromEntries(EXPRESSION_IDS.map(id => [id, frameLevel(ordered, r.predictions, id, { trimmed: true, ...opts })])),
        untrimmed: Object.fromEntries(EXPRESSION_IDS.map(id => [id, frameLevel(ordered, r.predictions, id, { trimmed: false, ...opts })])) },
      trial_level: trialLevel(ordered, r.events, r.blinkEvents, g.transitionMs), event_count: r.events.length, blink_event_count: r.blinkEvents.filter(e => e.category === 'blink').length,
      eye_closure_event_count: r.blinkEvents.filter(e => e.category === 'eye_closure').length, events: r.events.map(e => ({ id: e.id, expression: e.expression, timestamp: e.timestamp, detection_start_time: e.detection_start_time, duration_ms: e.duration_ms, score: e.score, threshold: e.threshold, overlaps_blink: e.overlaps_blink })) };
  }
  return { evaluation_kind: independent ? 'independent_test' : 'in_sample_calibration_data', independent_test: independent, session_id: session?.id ?? null, profile_id: profile?.profile_id ?? null,
    label_source: 'prompted_proxy_not_manually_verified', transition_settings: opts, total_frames: ordered.length, methods: out,
    warning: independent ? 'Prompted labels are approximate proxies; small single-user sample.' : 'NOT an independent test: these frames were or may have been used for calibration. Do not report as test accuracy.' };
}
