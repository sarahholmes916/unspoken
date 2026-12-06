import { EXPRESSION_IDS, configure } from './config.mjs';

// Heuristic evidence indicator (NOT a probability): margin of the score over its active threshold.
export function confidenceOf(current, detection, overlapsBlink) {
  const margin = current.score - current.threshold;
  const level = detection.quality !== 'usable' || overlapsBlink || margin < 0.05 ? 'low' : margin < 0.15 ? 'moderate' : 'high';
  return { margin, level, basis: 'score_minus_threshold_heuristic' };
}
export function createEventTracker(overrides = {}, sessionId = 'session') {
  const config = configure(overrides).temporal;
  if (!config.minDurationMs || Object.values(config.minDurationMs).some(v => !Number.isFinite(v) || v < 0)) throw new Error('Invalid temporal settings');
  if (!Number.isInteger(config.persistenceFrames) || config.persistenceFrames < 1 || !Number.isFinite(config.cooldownMs) || config.cooldownMs < 0 || !Number.isFinite(config.maxGapMs) || config.maxGapMs <= 0) throw new Error('Invalid temporal settings');
  let sequence = 0, previousTime = null;
  const states = Object.fromEntries(EXPRESSION_IDS.map(id => [id, { score: null, baseline: null, delta: null,
    detection_start_time: null, duration_ms: 0, status: 'inactive', last_detection_timestamp: null,
    consecutive_frames: 0, last_event_timestamp: null, active_event: null, blink_overlap: false }]));
  function end(state, timestamp, reason) {
    if (state.active_event) Object.assign(state.active_event, { ended_at: timestamp, end_reason: reason, status: 'ended', final_confidence: { ...state.active_event.confidence } });
    state.active_event = null;
    state.consecutive_frames = 0;
    state.detection_start_time = null;
    state.duration_ms = 0;
    state.blink_overlap = false;
    state.status = 'inactive';
  }
  function reset(timestamp = previousTime, reason = 'reset') {
    for (const state of Object.values(states)) end(state, timestamp, reason);
    previousTime = null; // Preserve cooldown timestamps across interruptions.
  }
  // context.blink_suppressed: a blink is in progress or just ended. Squint accumulation is then frozen (neither advanced
// nor reset) so a blink cannot create a squint event, while a sustained squint that a blink merely interrupts survives.
function update(detection, timestamp, context = {}) {
    if (!Number.isFinite(timestamp)) throw new Error('A finite measured timestamp is required');
    if (previousTime !== null && timestamp <= previousTime) return []; // Duplicate decoded frame / stale clock.
    if (previousTime !== null && timestamp - previousTime > config.maxGapMs) reset(timestamp, 'tracking_gap');
    previousTime = timestamp;
    const events = [];
    for (const id of EXPRESSION_IDS) {
      const current = detection.expressions[id], state = states[id];
      Object.assign(state, { score: current.score, baseline: current.baseline, delta: current.delta });
      if (id === 'squint' && context.blink_suppressed === true) {
        state.blink_overlap = true;
        if (state.active_event) state.active_event.overlaps_blink = true;
        if (!state.active_event && state.consecutive_frames) state.status = 'pending';
        continue;
      }
      if (current.detected !== true) {
        end(state, timestamp, current.detected === null ? 'uncertain_or_missing' : 'below_threshold');
        state.status = current.detected === null ? 'uncertain' : 'inactive';
        continue;
      }
      if (!state.consecutive_frames) state.detection_start_time = timestamp;
      state.consecutive_frames++;
      state.last_detection_timestamp = timestamp;
      state.duration_ms = timestamp - state.detection_start_time;
      if (state.active_event) {
        Object.assign(state.active_event, { duration_ms: state.duration_ms, last_detection_timestamp: timestamp,
          latest_score: current.score, peak_score: Math.max(state.active_event.peak_score, current.score) });
        const confidence = confidenceOf(current, detection, state.blink_overlap);
        Object.assign(state.active_event, { confidence, final_confidence: { ...confidence }, tracking_quality: detection.quality });
        if (confidence.margin > state.active_event.peak_confidence.margin) state.active_event.peak_confidence = { ...confidence };
        continue;
      }
      state.status = 'pending';
      if (state.consecutive_frames < config.persistenceFrames || state.duration_ms < (config.minDurationMs?.[id] ?? 0)) continue;
      if (state.last_event_timestamp !== null && timestamp - state.last_event_timestamp < config.cooldownMs) {
        state.status = 'cooldown';
        continue;
      }
      const event = { id: `${sessionId}-${++sequence}`, timestamp, expression: id, score: current.score,
        baseline: current.baseline, delta: current.delta, threshold: current.threshold, mode: detection.mode,
        detection_start_time: state.detection_start_time, duration_ms: state.duration_ms,
        confirmation_duration_ms: state.duration_ms, last_detection_timestamp: timestamp,
        latest_score: current.score, peak_score: current.score, status: 'detected', source: 'mediapipe',
        supporting_features: { ...detection.supporting_features }, user_feedback: null,
        category: 'expression', reaction_eligible: true, calibration_method: detection.calibration_method ?? null,
        threshold_status: current.threshold_status ?? null, tracking_quality: detection.quality ?? null,
        overlaps_blink: state.blink_overlap, confidence: confidenceOf(current, detection, state.blink_overlap) };
      event.initial_confidence = { ...event.confidence }; event.peak_confidence = { ...event.confidence }; event.final_confidence = { ...event.confidence };
      state.active_event = event;
      state.last_event_timestamp = timestamp;
      state.status = 'confirmed';
      events.push(event);
    }
    return events;
  }
  return { update, reset, states };
}
