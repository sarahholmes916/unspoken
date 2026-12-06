import test from 'node:test';
import assert from 'node:assert/strict';
import { buildGuidedSchedule, createGuidedSession, segmentAt, INSTRUCTIONS } from '../multi-expression/guided.mjs';
import { GUIDED_EXPRESSIONS, EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { runSynthSession } from './synth.mjs';
import { blend } from './helpers.mjs';

test('schedule: neutral 10 s, then 3 trials of each of 6 categories with 2-3 s rests and 2 s holds', () => {
  const s = buildGuidedSchedule();
  assert.deepEqual(s.segments[0], { ...s.segments[0], phase: 'neutral', duration_ms: 10000, start_ms: 0, index: 0 });
  const holds = s.segments.filter(x => x.phase === 'hold');
  assert.equal(holds.length, 18);
  for (const id of GUIDED_EXPRESSIONS) assert.equal(holds.filter(h => h.label === id).length, 3, id);
  assert.ok(holds.filter(h => h.label !== 'blink').every(h => h.duration_ms === 2000));
  const rests = s.segments.filter(x => x.phase === 'rest');
  assert.equal(rests.length, 18);
  assert.ok(rests.every(r => r.duration_ms >= 2000 && r.duration_ms <= 3000));
  // contiguous, ordered, no overlap
  s.segments.forEach((seg, i) => { assert.equal(seg.index, i); if (i) assert.equal(seg.start_ms, s.segments[i - 1].start_ms + s.segments[i - 1].duration_ms); });
  assert.equal(s.total_ms, s.segments.at(-1).start_ms + s.segments.at(-1).duration_ms);
  // rounds interleave expressions: trial 1 of everything precedes trial 2 of anything
  const order = holds.map(h => h.trial); assert.deepEqual(order, [...order].sort((a, b) => a - b));
  assert.ok(GUIDED_EXPRESSIONS.every(id => INSTRUCTIONS[id]));
  assert.equal(segmentAt(s, -1), null); assert.equal(segmentAt(s, s.total_ms), null); assert.equal(segmentAt(s, 0).phase, 'neutral');
});

test('schedule options and validation', () => {
  const only = buildGuidedSchedule({ expressions: ['blink', 'squint'], neutralMs: 0, trials: 2 });
  assert.equal(only.segments.filter(x => x.phase === 'hold').length, 4);
  assert.notEqual(only.segments[0].phase, 'neutral');
  assert.throws(() => buildGuidedSchedule({ expressions: ['wink'] }));
  assert.throws(() => buildGuidedSchedule({ expressions: [] }));
  assert.throws(() => buildGuidedSchedule({ trials: 0 }));
  assert.throws(() => buildGuidedSchedule({ holdMs: -1 }));
});

test('nothing is collected until the user explicitly starts, nor during the countdown', () => {
  const s = createGuidedSession(buildGuidedSchedule({ trials: 1 }), { id: 'x' });
  assert.equal(s.addFrame(100, blend()), null);
  assert.equal(s.state, 'idle'); assert.equal(s.frames.length, 0);
  s.start(1000);
  assert.equal(s.addFrame(1500, blend()), null);                 // countdown
  assert.equal(s.describe(1500).stage, 'countdown');
  const f = s.addFrame(4100, blend());
  assert.equal(f.phase, 'neutral'); assert.equal(f.trial_id, 'neutral-stage'); assert.equal(f.prompted_label, 'neutral');
  assert.throws(() => s.start(5000));
});

test('describe() exposes stage, expression, trial number, countdown, progress and next instruction', () => {
  const sched = buildGuidedSchedule({ trials: 3 }), s = createGuidedSession(sched);
  s.start(0);
  const d = s.describe(3000 + 10000 + 2600); // inside first ready/hold region
  assert.equal(d.stage, 'B: expression trials'); assert.equal(d.trial, 1); assert.equal(d.trials, 3);
  assert.ok(d.remaining_s > 0 && d.progress > 0 && d.progress < 1); assert.ok(d.next.startsWith('Next:')); assert.ok(d.instruction);
  assert.equal(s.describe(3500).stage, 'A: neutral calibration');
});

test('frames store raw features, timestamps, trial ids and prompted labels; missing faces are flagged', () => {
  const session = runSynthSession({ seed: 3, schedule: { trials: 1, expressions: ['blink', 'smile'] }, faceLossAt: (seg, el) => seg.phase === 'rest' && el % 1000 < 100 });
  assert.equal(session.state, 'complete');
  const f = session.frames;
  assert.ok(f.length > 500);
  assert.ok(f.every(x => x.session_id && x.trial_id && x.prompted_label && Number.isFinite(x.timestamp) && 'raw_blendshapes' in x && x.label_source === 'prompted_proxy'));
  const present = f.filter(x => x.face_present), absent = f.filter(x => !x.face_present);
  assert.ok(absent.length > 0 && present.length > absent.length);
  assert.ok(absent.every(x => Object.keys(x.raw_blendshapes).length === 0));
  assert.ok(present.every(x => typeof x.raw_blendshapes.jawOpen === 'number'));
  assert.ok(f.some(x => x.trial_id === 'smile-1' && x.phase === 'hold'));
  assert.ok(f.every((x, i) => i === 0 || x.timestamp > f[i - 1].timestamp));
});

test('pause stops collection; resume repeats the interrupted unit so trials are never stitched', () => {
  const sched = buildGuidedSchedule({ trials: 1, expressions: ['smile'] }), s = createGuidedSession(sched);
  s.start(0);
  for (let t = 3000; t < 3000 + 10000 + 3000 + 1500; t += 33) s.addFrame(t, blend());   // through neutral, rest, into ready/hold
  const before = s.frames.length, last = s.frames.at(-1);
  s.pause(17500);
  assert.equal(s.addFrame(20100, blend()), null);
  assert.equal(s.frames.length, before);
  s.resume(25000);
  assert.equal(s.restartedUnits, 1);
  assert.ok(s.frames.every(f => f.segment_index < last.segment_index));   // partial unit discarded
  const f = s.addFrame(25040, blend());
  assert.equal(f.phase, 'rest');                                          // resumes at the start of the unit's rest period
  assert.ok(f.segment_elapsed_ms < 100);
});

test('cancel keeps state but stops collecting; completion is detected from real timestamps', () => {
  const s = createGuidedSession(buildGuidedSchedule({ trials: 1, expressions: ['smile'] }));
  s.start(0); s.addFrame(4000, blend()); s.cancel(5000, 'user');
  assert.equal(s.state, 'cancelled'); assert.equal(s.addFrame(6000, blend()), null); assert.equal(s.summary().cancel_reason, 'user');
  const done = runSynthSession({ seed: 4, schedule: { trials: 1, expressions: ['smile'] } });
  assert.equal(done.state, 'complete'); assert.equal(done.summary().state, 'complete');
  assert.ok(EXPRESSION_IDS.includes('smile'));
});
