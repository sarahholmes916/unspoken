import { GUIDED_EXPRESSIONS, SUPPLEMENTAL_IDS, EXPRESSIONS, configure } from './config.mjs';

export const INSTRUCTIONS = Object.freeze({
  frowning:'Pull the corners of your mouth downward. Vary intensity naturally.',
  lip_pressing:'Gently press your lips together without opening your mouth. Vary intensity naturally.',
  eye_widening:'Open your eyes wider than their neutral resting position. Vary intensity naturally.',
  blink: 'Blink naturally 2–3 times. Do not squint.',
  squint: 'Narrow your eyes and hold for 2 seconds.',
  smile: 'Smile and hold for 2 seconds.',
  raised_eyebrows: 'Raise your eyebrows and hold for 2 seconds.',
  brow_furrow: 'Furrow your eyebrows and hold for 2 seconds.',
  mouth_opening: 'Open your mouth and hold for 2 seconds.',
  neutral: 'Relax your face and look at the screen naturally.',
});
export const guidedName = id => id === 'blink' ? 'Normal blinking' : id === 'neutral' ? 'Neutral' : EXPRESSIONS[id]?.name ?? id;

// Schedule: [neutral stage] then, per round, for each expression: rest -> ready (unlabeled lead-in) -> hold (labeled).
// Rounds interleave expressions so the round number is a natural cross-validation fold (trial-level, not frame-level).
export function buildGuidedSchedule(options = {}) {
  const g = { ...configure().guided, ...options };
  const expressions = options.expressions ?? GUIDED_EXPRESSIONS;
  if (!Array.isArray(expressions) || !expressions.length || expressions.some(id => ![...GUIDED_EXPRESSIONS,...SUPPLEMENTAL_IDS].includes(id))) throw new Error('Unknown or empty guided expression list');
  if (!Number.isInteger(g.trials) || g.trials < 1 || g.trials > 10) throw new Error('Trials must be an integer from 1 to 10');
  for (const key of ['holdMs', 'blinkWindowMs', 'readyMs', 'restMs']) if (!Number.isFinite(g[key]) || g[key] <= 0) throw new Error(`Invalid ${key}`);
  if (!Number.isFinite(g.neutralMs) || g.neutralMs < 0) throw new Error('Invalid neutralMs');
  const segments = []; let t = 0, restCount = 0;
  const push = seg => { segments.push({ ...seg, index: segments.length, start_ms: t }); t += seg.duration_ms; };
  if (g.neutralMs > 0) push({ stage: 'neutral', phase: 'neutral', label: 'neutral', trial: 0, fold: null, trial_id: 'neutral-stage', duration_ms: g.neutralMs, instruction: INSTRUCTIONS.neutral });
  for (let round = 1; round <= g.trials; round++) for (const id of expressions) {
    const trial_id = `${id}-${round}`;
    push({ stage: 'trials', phase: 'rest', label: 'neutral', trial: round, fold: round, trial_id: `rest-${++restCount}`, duration_ms: g.restMs, upcoming: id, instruction: INSTRUCTIONS.neutral });
    push({ stage: 'trials', phase: 'ready', label: id, trial: round, fold: round, trial_id, duration_ms: g.readyMs, instruction: `Get ready: ${INSTRUCTIONS[id]}` });
    push({ stage: 'trials', phase: 'hold', label: id, trial: round, fold: round, trial_id, duration_ms: id === 'blink' ? g.blinkWindowMs : g.holdMs, instruction: INSTRUCTIONS[id] });
  }
  return { segments, total_ms: t, trials: g.trials, expressions: [...expressions], settings: { ...g }, trial_count: g.trials * expressions.length };
}
export function segmentAt(schedule, elapsedMs) {
  if (elapsedMs < 0 || elapsedMs >= schedule.total_ms) return null;
  return schedule.segments.find(s => elapsedMs >= s.start_ms && elapsedMs < s.start_ms + s.duration_ms) ?? null;
}
// First segment of the "unit" that must be repeated if a pause interrupts it (neutral stage, or rest+ready+hold).
function unitStart(schedule, segment) {
  if (segment.phase === 'neutral' || segment.phase === 'rest') return segment;
  let i = segment.index; while (i > 0 && schedule.segments[i].phase !== 'rest') i--;
  return schedule.segments[i];
}

// Pure, clock-injected controller. Nothing is collected until start(ts); a 3-second countdown precedes the first segment.
export function createGuidedSession(schedule, { id = `guided-${Date.now()}`, purpose = 'calibration', countdownMs = configure().guided.countdownMs } = {}) {
  let state = 'idle', startedAt = null, pausedAt = null, pausedTotal = 0, finishedAt = null, restartedUnits = 0;
  let frames = [];
  const session = {
    get id() { return id; }, get purpose() { return purpose; }, get schedule() { return schedule; }, get state() { return state; },
    get frames() { return frames; }, get restartedUnits() { return restartedUnits; }, get finishedAt() { return finishedAt; },
    get active() { return state === 'running' || state === 'paused'; },
    elapsed(ts) { if (startedAt === null) return null; return (state === 'paused' ? pausedAt : ts) - startedAt - pausedTotal; },
    start(ts) {
      if (state !== 'idle') throw new Error(`Cannot start a session that is ${state}`);
      state = 'running'; startedAt = ts + countdownMs; return session;
    },
    pause(ts) { if (state === 'running') { state = 'paused'; pausedAt = ts; } return session; },
    // Resuming repeats the interrupted unit so a trial is never stitched together across a pause.
    resume(ts) {
      if (state !== 'paused') return session;
      const elapsed = pausedAt - startedAt - pausedTotal, segment = segmentAt(schedule, elapsed);
      let target = elapsed;
      if (segment) {
        const first = unitStart(schedule, segment);
        if (first.start_ms < elapsed) restartedUnits++;
        target = first.start_ms; frames = frames.filter(f => f.segment_index < first.index);
      }
      pausedTotal = ts - startedAt - target; pausedAt = null; state = 'running'; return session;
    },
    cancel(ts, reason = 'cancelled') { if (session.active) { state = 'cancelled'; finishedAt = ts; session.cancelReason = reason; } return session; },
    tick(ts) {
      if (state === 'running' && session.elapsed(ts) >= schedule.total_ms) { state = 'complete'; finishedAt = ts; }
      return session.describe(ts);
    },
    // Records a frame only while running and after the countdown. Face-missing frames are kept but flagged.
    addFrame(ts, raw) {
      session.tick(ts);
      if (state !== 'running') return null;
      const elapsed = session.elapsed(ts), seg = segmentAt(schedule, elapsed);
      if (!seg) return null;
      const present = Boolean(raw && typeof raw === 'object' && Object.keys(raw).length);
      const frame = { timestamp: ts, session_id: id, purpose, elapsed_ms: elapsed, segment_index: seg.index, segment_elapsed_ms: elapsed - seg.start_ms,
        stage: seg.stage, phase: seg.phase, trial_id: seg.trial_id, trial: seg.trial, fold: seg.fold, prompted_label: seg.label,
        label_source: 'prompted_proxy', face_present: present, raw_blendshapes: present ? { ...raw } : {} };
      frames.push(frame); return frame;
    },
    // Everything the UI needs to show: stage, expression, trial number, countdown, progress, next action.
    describe(ts) {
      if (state === 'idle') return { state, text: 'Not started' };
      const elapsed = session.elapsed(ts);
      if (state === 'cancelled' || state === 'complete') return { state, progress: state === 'complete' ? 1 : Math.max(0, elapsed) / schedule.total_ms };
      if (elapsed < 0) return { state, stage: 'countdown', countdown_s: -elapsed / 1000, instruction: 'Get comfortable and face the camera. Nothing is recorded yet.', progress: 0 };
      const seg = segmentAt(schedule, elapsed) ?? schedule.segments.at(-1), next = schedule.segments[seg.index + 1] ?? null;
      const expression = seg.phase === 'rest' ? seg.upcoming : seg.label;
      return { state, stage: seg.stage === 'neutral' ? 'A: neutral calibration' : 'B: expression trials', phase: seg.phase, expression,
        expression_name: guidedName(seg.phase === 'rest' && seg.upcoming ? seg.upcoming : seg.label), trial: seg.trial || null, trials: schedule.trials,
        remaining_s: (seg.start_ms + seg.duration_ms - elapsed) / 1000, instruction: seg.instruction,
        next: next ? (next.phase === 'ready' ? `Next: ${guidedName(next.label)} — ${INSTRUCTIONS[next.label]}` : `Next: ${next.phase}`) : 'Finishing',
        progress: Math.min(1, elapsed / schedule.total_ms), segment_index: seg.index };
    },
    summary() { return { id, purpose, state, started_at: startedAt, finished_at: finishedAt, paused_total_ms: pausedTotal, restarted_units: restartedUnits,
      cancel_reason: session.cancelReason ?? null, schedule_total_ms: schedule.total_ms, expressions: schedule.expressions, trials: schedule.trials,
      settings: schedule.settings, frame_count: frames.length, valid_frame_count: frames.filter(f => f.face_present).length }; },
  };
  return session;
}
