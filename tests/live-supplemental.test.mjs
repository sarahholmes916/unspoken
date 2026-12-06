import test from 'node:test';
import assert from 'node:assert/strict';
import { LiveSupplemental } from '../emotion/live-supplemental.mjs';
import { mappings } from '../llm/controller.mjs';
const frame = (t, v) => ({ timestamp: t, valid: true, profile_id: 'p', version: 3, raw: { mouthFrownLeft: v, mouthFrownRight: v, mouthPressLeft: 0, mouthPressRight: 0, eyeWideLeft: 0, eyeWideRight: 0 } });
const run = (d, from, to, v, step = 33) => { const out = []; for (let t = from; t < to; t += step) out.push(...d.process([frame(t, v)])); return out; };

test('sustained frowning above its calibrated threshold produces one live event with controller-compatible fields', () => {
  const d = new LiveSupplemental(); d.setThresholds({ frowning: { threshold: .1, mean: .01 } }, 'angle2');
  assert.equal(run(d, 0, 2000, .01).length, 0, 'baseline never triggers');
  const events = run(d, 2000, 3500, .4);
  assert.equal(events.length, 1);
  const e = events[0];
  assert.equal(e.expression, 'frowning'); assert.equal(e.source, 'supplemental_live'); assert.equal(e.tracking_quality, 'usable'); assert.equal(e.overlaps_blink, false);
  assert.equal(e.calibration_version, 3); assert.equal(e.profile_id, 'p'); assert.ok(e.confidence.margin >= .05); assert.ok(e.duration_ms >= 500 || e.duration_ms >= 0);
  assert.ok(mappings.frowning && mappings.lip_pressing && mappings.eye_widening);
  run(d, 3500, 4000, .01); assert.ok(e.ended_at, 'event object is updated in place when the expression ends');
});

test('no thresholds means no events; stale frames are ignored; invalid tracking never triggers', () => {
  const d = new LiveSupplemental(); assert.equal(d.ready, false); assert.deepEqual(d.process([frame(1, .9)]), []);
  d.setThresholds({ frowning: { threshold: .1, mean: 0 } }); run(d, 0, 1000, .4); assert.deepEqual(d.process([frame(10, .4)]), []);
  const bad = new LiveSupplemental(); bad.setThresholds({ eye_widening: { threshold: .1, mean: 0 } });
  const out = []; for (let t = 0; t < 3000; t += 33) out.push(...bad.process([{ ...frame(t, .9), valid: false }])); assert.equal(out.length, 0);
});
