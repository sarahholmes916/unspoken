// SYNTHETIC feature sequences for unit tests only. Never present results from these as real experimental performance.
import { EXPRESSIONS } from '../multi-expression/config.mjs';
import { buildGuidedSchedule, createGuidedSession, segmentAt } from '../multi-expression/guided.mjs';
import { blend } from './helpers.mjs';

export function rng(seed = 1) { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; }; }

// Builds one frame of raw blendshapes for a given moment inside a segment.
export function rawFor(seg, segElapsed, rand, { amp = 0.6, blinkPeak = 0.85, squintAmp = 0.5, blinkTimes = [500, 1400, 2300], noise = 0.01 } = {}) {
  const n = () => (rand() - 0.5) * 2 * noise;
  const raw = blend({}, 0.02);
  for (const k of Object.keys(raw)) raw[k] = Math.max(0, Math.min(1, raw[k] + n()));
  if (seg.phase !== 'hold') return raw;
  const ramp = Math.min(1, segElapsed / 300);
  if (seg.label === 'blink') {
    for (const t of blinkTimes) if (segElapsed >= t && segElapsed < t + 140) {
      raw.eyeBlinkLeft = raw.eyeBlinkRight = blinkPeak;
      raw.eyeSquintLeft = raw.eyeSquintRight = 0.18; // lids closing also raise squint a bit
    }
    return raw;
  }
  const level = seg.label === 'squint' ? squintAmp : amp;
  for (const k of EXPRESSIONS[seg.label].features) raw[k] = Math.max(0, Math.min(1, 0.02 + (level - 0.02) * ramp + n()));
  if (seg.label === 'squint') raw.eyeBlinkLeft = raw.eyeBlinkRight = 0.15;
  return raw;
}
// Runs a full guided session on a synthetic clock (~30 fps with jittered frame times) and returns the finished session.
export function runSynthSession(options = {}) {
  const { seed = 1, t0 = 5_000_000, id = `synth-${seed}`, purpose = 'calibration', schedule: scheduleOptions = {}, faceLossAt = null, ...rawOptions } = options;
  const schedule = buildGuidedSchedule(scheduleOptions), rand = rng(seed), session = createGuidedSession(schedule, { id, purpose, countdownMs: 3000 });
  let ts = t0; session.start(ts);
  while (session.state === 'running') {
    ts += 30 + Math.floor(rand() * 7);
    const elapsed = session.elapsed(ts), seg = segmentAt(schedule, elapsed);
    const lost = faceLossAt && seg && faceLossAt(seg, elapsed);
    session.addFrame(ts, seg && !lost ? rawFor(seg, elapsed - seg.start_ms, rand, rawOptions) : null);
    if (elapsed > schedule.total_ms + 100) session.tick(ts);
  }
  return session;
}
