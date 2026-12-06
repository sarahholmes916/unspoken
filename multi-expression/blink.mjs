import { configure } from './config.mjs';
import { validScore } from './detection.mjs';

// Blink detector. Signal = mean(eyeBlinkLeft, eyeBlinkRight), both eyes must be closing (not a wink).
// An episode starts when the signal reaches onsetThreshold and ends when it falls below offsetThreshold
// (hysteresis). Duration is measured with real frame timestamps, never an assumed frame rate:
//   duration < minDurationMs            -> rejected as too brief (noise), no event
//   minDurationMs..maxDurationMs        -> 'blink' event
//   duration > maxDurationMs            -> 'eye_closure' event (prolonged closure, not a blink)
// Tracking loss or a timestamp gap during an episode discards it (no event is invented).
// While an episode is active, and for guardMs after it, `suppressed` is true so squint events can be held.
// Blink events are never reaction-eligible: they must not trigger LLM prompting.
export function createBlinkTracker(overrides = {}, sessionId = 'session') {
  const cfg = configure(overrides).blink;
  if (!(cfg.onsetThreshold > cfg.offsetThreshold && cfg.offsetThreshold > 0 && cfg.onsetThreshold <= 1)
    || !(cfg.minDurationMs >= 0 && cfg.maxDurationMs > cfg.minDurationMs) || !(cfg.guardMs >= 0) || !(cfg.maxGapMs > 0)) throw new Error('Invalid blink settings');
  let episode = null, previous = null, lastEnd = -Infinity, sequence = 0;
  const counters = { blinks: 0, eye_closures: 0, rejected_too_brief: 0, discarded_tracking_loss: 0 };
  const snapshot = (timestamp, signal, extra = {}) => ({ events: [], signal, active: episode !== null,
    suppressed: episode !== null || (Number.isFinite(timestamp) && timestamp - lastEnd < cfg.guardMs), ...extra });
  function reset() { episode = null; previous = null; lastEnd = -Infinity; }
  function update(raw, timestamp) {
    if (!Number.isFinite(timestamp)) throw new Error('A finite measured timestamp is required');
    if (previous !== null && timestamp <= previous) return snapshot(timestamp, null);
    const gap = previous !== null && timestamp - previous > cfg.maxGapMs;
    previous = timestamp;
    const left = raw?.eyeBlinkLeft, right = raw?.eyeBlinkRight, valid = validScore(left) && validScore(right);
    if (episode && (!valid || gap)) { counters.discarded_tracking_loss++; episode = null; }
    if (!valid) return snapshot(timestamp, null);
    const signal = (left + right) / 2;
    if (!episode) {
      if (signal >= cfg.onsetThreshold && Math.min(left, right) >= cfg.bilateralRatio * cfg.onsetThreshold) episode = { start: timestamp, peak: signal, peak_time: timestamp };
      return snapshot(timestamp, signal);
    }
    if (signal >= cfg.offsetThreshold) {
      if (signal > episode.peak) { episode.peak = signal; episode.peak_time = timestamp; }
      return snapshot(timestamp, signal);
    }
    const duration = timestamp - episode.start, finished = episode;
    episode = null; lastEnd = timestamp;
    const events = [];
    if (duration < cfg.minDurationMs) counters.rejected_too_brief++;
    else {
      const isBlink = duration <= cfg.maxDurationMs;
      counters[isBlink ? 'blinks' : 'eye_closures']++;
      events.push({ id: `${sessionId}-blink-${++sequence}`, category: isBlink ? 'blink' : 'eye_closure', expression: isBlink ? 'blink' : 'eye_closure',
        timestamp, start_time: finished.start, end_time: timestamp, duration_ms: duration, peak_score: finished.peak, peak_time: finished.peak_time,
        status: 'detected', source: 'mediapipe', reaction_eligible: false,
        note: 'Blinks are logged for analysis and ignored for LLM prompting.' });
    }
    return { ...snapshot(timestamp, signal), events };
  }
  return { update, reset, counters, config: cfg };
}
