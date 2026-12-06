import test from 'node:test';
import assert from 'node:assert/strict';
import { createBlinkTracker } from '../multi-expression/blink.mjs';
import { createEventTracker } from '../multi-expression/events.mjs';
import { detectExpressions } from '../multi-expression/detection.mjs';
import { blend, expressionOn } from './helpers.mjs';

const eyes = (v, extra = {}) => blend({ eyeBlinkLeft: v, eyeBlinkRight: v, ...extra });
// Feed a signal pattern [value, ms-to-next] with irregular timestamps.
function feed(tracker, steps, t0 = 1000) {
  let t = t0; const events = [];
  for (const [value, dt] of steps) { events.push(...tracker.update(eyes(value), t).events); t += dt; }
  return events;
}
const frames = (n, v, dt = 33) => Array.from({ length: n }, () => [v, dt]);

test('brief closure of normal blink duration becomes a blink event that is not reaction-eligible', () => {
  const t = createBlinkTracker({}, 's');
  const events = feed(t, [...frames(5, 0.02), ...frames(4, 0.8), ...frames(5, 0.02)]);
  assert.equal(events.length, 1);
  assert.equal(events[0].category, 'blink');
  assert.ok(events[0].duration_ms >= 100 && events[0].duration_ms <= 400);
  assert.equal(events[0].reaction_eligible, false);
});

test('duration uses real timestamps, not frame counts (slow camera vs fast camera)', () => {
  const slow = feed(createBlinkTracker(), [...frames(3, 0.02, 100), [0.8, 100], [0.8, 100], ...frames(3, 0.02, 100)]);
  assert.equal(slow.length, 1);                       // 2 frames over ~200 ms
  const fast = feed(createBlinkTracker(), [...frames(3, 0.02, 10), ...frames(30, 0.8, 10), ...frames(3, 0.02, 10)]);
  assert.equal(fast.length, 1);
  assert.ok(Math.abs(fast[0].duration_ms - 300) <= 10); // 30 frames at 10 ms
});

test('too-brief spikes are rejected and long closures are not blinks', () => {
  const t = createBlinkTracker();
  assert.equal(feed(t, [...frames(3, 0.02), [0.9, 30], ...frames(3, 0.02)]).length, 0);
  assert.equal(t.counters.rejected_too_brief, 1);
  const closure = feed(createBlinkTracker(), [...frames(3, 0.02), ...frames(25, 0.9), ...frames(3, 0.02)]);
  assert.equal(closure.length, 1);
  assert.equal(closure[0].category, 'eye_closure');
  assert.equal(closure[0].reaction_eligible, false);
});

test('a one-eyed closure (wink) is not a blink', () => {
  const t = createBlinkTracker(); let n = 0, ts = 0;
  for (let i = 0; i < 15; i++) n += t.update(blend({ eyeBlinkLeft: i > 3 && i < 10 ? 0.9 : 0.02, eyeBlinkRight: 0.02 }), (ts += 33)).events.length;
  assert.equal(n, 0);
});

test('tracking loss or a timestamp gap discards the episode instead of inventing an event', () => {
  const t = createBlinkTracker(); let ts = 0;
  t.update(eyes(0.02), (ts += 33)); t.update(eyes(0.9), (ts += 33)); t.update(eyes(0.9), (ts += 33));
  assert.equal(t.update(null, (ts += 33)).events.length, 0);
  assert.equal(t.update(eyes(0.02), (ts += 33)).events.length, 0);
  assert.equal(t.counters.discarded_tracking_loss, 1);
  const g = createBlinkTracker(); g.update(eyes(0.9), 0); g.update(eyes(0.9), 33);
  assert.equal(g.update(eyes(0.02), 1000).events.length, 0); // 967 ms gap
  assert.throws(() => g.update(eyes(0.1), NaN));
  assert.throws(() => createBlinkTracker({ blink: { onsetThreshold: 0.2, offsetThreshold: 0.3 } }));
});

test('suppression covers the blink and a guard interval after it', () => {
  const t = createBlinkTracker({ blink: { guardMs: 150 } }); let ts = 1000;
  t.update(eyes(0.02), ts); assert.equal(t.update(eyes(0.02), (ts += 33)).suppressed, false);
  assert.equal(t.update(eyes(0.9), (ts += 33)).suppressed, true);
  t.update(eyes(0.9), (ts += 33)); t.update(eyes(0.9), (ts += 33)); t.update(eyes(0.9), (ts += 33));
  assert.equal(t.update(eyes(0.02), (ts += 33)).suppressed, true);   // just ended
  assert.equal(t.update(eyes(0.02), (ts += 33)).suppressed, true);
  assert.equal(t.update(eyes(0.02), (ts += 200)).suppressed, false); // guard expired
});

// ---- Blink vs squint at the event level ---------------------------------------------------------------------
function run(steps) {
  const blink = createBlinkTracker(), ev = createEventTracker({}), out = { squint: [], blinks: [] }; let t = 10_000;
  for (const { blinkV = 0.02, squintV = 0.02, dt = 33 } of steps) {
    const raw = blend({ eyeBlinkLeft: blinkV, eyeBlinkRight: blinkV, eyeSquintLeft: squintV, eyeSquintRight: squintV });
    const b = blink.update(raw, t); out.blinks.push(...b.events);
    out.squint.push(...ev.update(detectExpressions(raw), t, { blink_suppressed: b.suppressed }).filter(e => e.expression === 'squint'));
    t += dt;
  }
  return out;
}
const rep = (n, o) => Array.from({ length: n }, () => o);

test('an ordinary blink never produces a squint event, even when squint coefficients rise with it', () => {
  const r = run([...rep(5, {}), ...rep(2, { squintV: 0.5 }), ...rep(5, { blinkV: 0.85, squintV: 0.5 }), ...rep(4, { squintV: 0.5 }), ...rep(10, {})]);
  assert.equal(r.blinks.length, 1);
  assert.equal(r.squint.length, 0);
});

test('a sustained squint becomes an event only after the minimum sustained duration', () => {
  const short = run([...rep(5, {}), ...rep(10, { squintV: 0.5, blinkV: 0.1 }), ...rep(5, {})]);  // ~330 ms
  assert.equal(short.squint.length, 0);
  const sustained = run([...rep(5, {}), ...rep(25, { squintV: 0.5, blinkV: 0.1 }), ...rep(5, {})]); // ~825 ms
  assert.equal(sustained.squint.length, 1);
  assert.ok(sustained.squint[0].duration_ms >= 500);
  assert.equal(sustained.squint[0].overlaps_blink, false);
  assert.equal(sustained.blinks.length, 0);
});

test('a blink in the middle of a sustained squint is logged, flagged as overlap, and does not cancel the squint', () => {
  const r = run([...rep(3, {}), ...rep(8, { squintV: 0.5, blinkV: 0.1 }), ...rep(5, { squintV: 0.5, blinkV: 0.9 }), ...rep(20, { squintV: 0.5, blinkV: 0.1 }), ...rep(5, {})]);
  assert.equal(r.blinks.length, 1);
  assert.equal(r.squint.length, 1);
  assert.equal(r.squint[0].overlaps_blink, true);
  assert.equal(r.squint[0].confidence.level, 'low'); // overlap lowers evidence quality
  assert.equal(r.squint[0].reaction_eligible, true);
});

test('simultaneous expressions still work alongside squint suppression', () => {
  const ev = createEventTracker({}); let t = 0, got = [];
  for (let i = 0; i < 5; i++) got.push(...ev.update(detectExpressions(blend({ ...expressionOn('smile', 0.7), ...expressionOn('brow_furrow', 0.6) })), (t += 33), { blink_suppressed: true }));
  assert.deepEqual(got.map(e => e.expression).sort(), ['brow_furrow', 'smile']);
});

test('events carry calibration method, tracking quality, threshold and confidence fields', () => {
  const ev = createEventTracker({}); let t = 0, e;
  for (let i = 0; i < 3; i++) e = ev.update(detectExpressions(blend(expressionOn('smile', 0.8))), (t += 33))[0] ?? e;
  assert.equal(e.calibration_method, 'fixed'); assert.equal(e.tracking_quality, 'usable'); assert.equal(e.threshold, 0.25);
  assert.equal(e.category, 'expression'); assert.equal(e.overlaps_blink, false); assert.equal(e.confidence.level, 'high');
  JSON.stringify(e);
});

test('blink suppression alone (no minimum duration) prevents a squint event during a blink', () => {
  const eventsWith = suppress => {
    const ev = createEventTracker({ temporal: { minDurationMs: { squint: 0 }, persistenceFrames: 3 } }); let t = 0, out = [];
    for (let i = 0; i < 8; i++) out.push(...ev.update(detectExpressions(blend({ eyeSquintLeft: 0.6, eyeSquintRight: 0.6 })), (t += 33), { blink_suppressed: suppress && i >= 1 }));
    return out.filter(e => e.expression === 'squint');
  };
  assert.equal(eventsWith(false).length, 1);   // control: without suppression the same signal does trigger
  assert.equal(eventsWith(true).length, 0);
});
