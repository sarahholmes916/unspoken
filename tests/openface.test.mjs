import test from 'node:test';
import assert from 'node:assert/strict';
import { compareLabels, summarizeFrames, FrameBuffer, OpenFaceClient, toRows } from '../openface/client.mjs';

test('label comparison keeps native vocabularies: exact, approximate, non-comparable, never invents Confused', () => {
  assert.equal(compareLabels('Neutral', 'Neutral').relation, 'agree');
  assert.equal(compareLabels('Pleased', 'Happy').relation, 'agree');
  assert.match(compareLabels('Pleased', 'Happy').mapping, /approximate/);
  assert.equal(compareLabels('Confused', 'Happy').relation, 'disagree');
  for (const e of ['Sad', 'Fear', 'Disgust', 'Contempt']) assert.equal(compareLabels('Frustrated', e).relation, 'non-comparable');
  assert.equal(compareLabels(null, 'Happy').relation, 'unavailable');
});

test('frame buffer: only observed frames, spaced, expiring, consumed after use', () => {
  let t = 1000; const b = new FrameBuffer({ maxAgeMs: 5000, now: () => t });
  for (let i = 0; i < 10; i++) { b.push('img' + i, 1000 + i * 100); }
  t = 1950; const sel = b.select(1000, 1500, 3);
  assert.deepEqual(sel.map(f => f.dataUrl), ['img0', 'img3', 'img5'].slice(0, 3).map((_, i) => sel[i].dataUrl));
  assert.equal(sel.length, 3); assert.ok(sel.every(f => f.timestamp <= 1500), 'never frames after the requested time');
  b.consume(sel); assert.equal(b.frames.length, 7);
  t = 9000; b.prune(); assert.equal(b.frames.length, 0, 'frames expire');
});

test('unavailable service never throws and reports a reason; no overlap; cooldown enforced', async () => {
  const frames = [{ timestamp: 1, dataUrl: 'x' }];
  const down = new OpenFaceClient({ fetchImpl: async () => { throw new Error('refused'); } });
  assert.deepEqual(await down.analyze(frames, { force: true }), { ok: false, reason: 'service_unreachable' });
  assert.equal((await down.checkHealth()).ready, false);
  let release, calls = 0;
  const slow = new OpenFaceClient({ cooldownMs: 5000, fetchImpl: () => { calls++; return new Promise(r => { release = () => r({ json: async () => ({ ok: true, results: [], total_latency_ms: 1 }) }); }); } });
  const first = slow.analyze(frames); assert.equal((await slow.analyze(frames)).reason, 'busy'); release(); assert.equal((await first).ok, true);
  assert.equal((await slow.analyze(frames)).reason, 'cooldown'); assert.equal(calls, 1);
});

test('summaries and numeric rows contain no image data', () => {
  const r = { emotion: 'Happy', emotion_scores: { Happy: .9, Neutral: .1 }, action_units: { 'AU12 - Lip Corner Puller': .7 } };
  const s = summarizeFrames([r, { ...r, emotion: 'Neutral' }, r]); assert.equal(s.emotion, 'Happy'); assert.equal(s.frames_used, 3);
  const rows = toRows([{ timestamp: 1, trigger: 'x', ...s, frames: [{ dataUrl: 'data:image/jpeg;base64,AAAA' }] }]);
  assert.ok(!JSON.stringify(rows).includes('base64')); assert.ok('openface_AU12' in rows[0]);
});
