import { LABELS, EXPRESSION_IDS, configure } from './config.mjs';

export function buildProtocol(selected = LABELS, rounds = 1, segmentMs = 5000) {
  if (!Number.isInteger(rounds) || rounds < 1 || rounds > 5 || !Number.isFinite(segmentMs) || segmentMs < 2000 || segmentMs > 15000) throw new Error('Invalid experiment timing');
  const labels = [...new Set(selected)].filter(id => LABELS.includes(id));
  if (!labels.length) throw new Error('Select at least one expression');
  const order = [];
  for (let round = 1; round <= rounds; round++) {
    if (labels.includes('neutral')) order.push({ label: 'neutral', round });
    for (const label of labels.filter(id => id !== 'neutral')) {
      order.push({ label, round });
      if (labels.includes('neutral')) order.push({ label: 'neutral', round });
    }
  }
  return order.map((segment, index) => ({ ...segment, index, start_ms: index * segmentMs, duration_ms: segmentMs }));
}
export function promptAt(protocol, elapsedMs) {
  if (elapsedMs < 0) return null;
  const segment = protocol.find(s => elapsedMs >= s.start_ms && elapsedMs < s.start_ms + s.duration_ms);
  return segment ? { ...segment, elapsed_ms: elapsedMs - segment.start_ms } : null;
}
export function evaluateFrames(frames, { transitionMs = configure().experiment.transitionMs, predictionKey = 'expressions' } = {}) {
  if (!Number.isFinite(transitionMs) || transitionMs < 0) throw new Error('Invalid transition interval');
  const exclusions = { transition: 0, missing_face: 0, missing_prompt: 0 };
  const eligible = frames.filter(frame => {
    if (!LABELS.includes(frame.prompted_label)) { exclusions.missing_prompt++; return false; }
    if (frame.segment_elapsed_ms < transitionMs) { exclusions.transition++; return false; }
    if (!frame.face_present) { exclusions.missing_face++; return false; }
    return true;
  });
  const perExpression = Object.fromEntries(LABELS.map(id => {
    let tp = 0, fp = 0, fn = 0, tn = 0, uncertain = 0;
    for (const frame of eligible) {
      const pred = frame[predictionKey]?.[id]?.detected;
      if (typeof pred !== 'boolean') { uncertain++; continue; }
      const actual = frame.prompted_label === id;
      if (actual && pred) tp++;
      else if (actual) fn++;
      else if (pred) fp++;
      else tn++;
    }
    return [id, { tp, fp, fn, tn, precision: tp + fp ? tp / (tp + fp) : null,
      recall: tp + fn ? tp / (tp + fn) : null, evaluated_frames: tp + fp + fn + tn,
      excluded_uncertain: uncertain, coverage: eligible.length ? (eligible.length - uncertain) / eligible.length : null,
      confusion_matrix: { rows: ['prompt_absent', 'prompt_present'], columns: ['predicted_absent', 'predicted_present'], values: [[tn, fp], [fn, tp]] } }];
  }));
  const uncertainFrames = eligible.filter(frame => LABELS.some(id => typeof frame[predictionKey]?.[id]?.detected !== 'boolean')).length;
  return { label_source: 'prompted_proxy_not_manually_verified', evaluation: 'one_vs_rest_multilabel',
    prediction_key: predictionKey, transition_ms: transitionMs, total_frames: frames.length,
    eligible_frames: eligible.length, excluded_frames: frames.length - eligible.length, exclusions,
    frames_with_any_uncertain_prediction: uncertainFrames, per_expression: perExpression };
}
function csvCell(value) {
  if (value === null || value === undefined) return '';
  let text = typeof value === 'object' ? JSON.stringify(value) : String(value);
  if (typeof value === 'string' && /^[=+@\-\t\r]/.test(text)) text = "'" + text;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}
export function toCSV(rows, headers = [...new Set(rows.flatMap(row => Object.keys(row)))]) {
  return [headers.map(csvCell).join(','), ...rows.map(row => headers.map(key => csvCell(row[key])).join(','))].join('\r\n');
}
export function framesToCSV(frames) {
  return toCSV(frames.map(frame => {
    const { raw_blendshapes, expressions, fixed_expressions, personalized_expressions, ...rest } = frame;
    const row = { ...rest, raw_blendshapes };
    for (const [key, value] of Object.entries(raw_blendshapes)) row[`raw_${key}`] = value;
    for (const id of [...EXPRESSION_IDS, 'neutral']) {
      const measurement = expressions[id];
      for (const key of ['score', 'baseline', 'delta', 'threshold', 'detected', 'status', 'reason']) row[`${id}_${key}`] = measurement[key];
      row[`${id}_fixed_detected`] = fixed_expressions[id].detected;
      row[`${id}_personalized_detected`] = personalized_expressions[id].detected;
      row[`${id}_personalized_threshold`] = personalized_expressions[id].threshold;
    }
    return row;
  }));
}
