import test from 'node:test';
import assert from 'node:assert/strict';
import { createEventTracker } from '../multi-expression/events.mjs';
import { detectExpressions } from '../multi-expression/detection.mjs';
import { interpretReaction, createUserFeedback, generateLLMContext } from '../multi-expression/reactions.mjs';
import { blend, expressionOn } from './helpers.mjs';

const furrow = () => detectExpressions(blend(expressionOn('brow_furrow', 0.6)));
const neutral = () => detectExpressions(blend());
const noFace = () => detectExpressions(null);
const confirmed = tracker => { let ev = null; for (let i = 0; i < 3; i++) ev = tracker.update(furrow(), i * 33)[0] ?? ev; return ev; };

test('requires 3 consecutive frames by default, then emits exactly one event', () => {
  const t = createEventTracker({}, 's');
  assert.equal(t.update(furrow(), 1000).length, 0);
  assert.equal(t.update(furrow(), 1033).length, 0);
  const ev = t.update(furrow(), 1066);
  assert.equal(ev.length, 1);
  assert.equal(ev[0].expression, 'brow_furrow');
  assert.equal(ev[0].detection_start_time, 1000);
  assert.equal(ev[0].duration_ms, 66);
  assert.equal(t.update(furrow(), 1100).length, 0);
  assert.equal(t.update(furrow(), 1133).length, 0);
  assert.equal(ev[0].duration_ms, 133);
  assert.equal(JSON.parse(JSON.stringify(ev[0])).id, ev[0].id);
});

test('configurable persistence; interruption restarts the count', () => {
  const t = createEventTracker({ temporal: { persistenceFrames: 2 } });
  t.update(furrow(), 0);
  assert.equal(t.update(furrow(), 30).length, 1);
  const t2 = createEventTracker({});
  t2.update(furrow(), 0); t2.update(furrow(), 30); t2.update(neutral(), 60);
  assert.equal(t2.update(furrow(), 90).length, 0);
});

test('cooldown suppresses re-trigger, then allows a new event', () => {
  const t = createEventTracker({ temporal: { cooldownMs: 2000 } });
  const run = start => { const out = []; for (let i = 0; i < 3; i++) out.push(...t.update(furrow(), start + i * 33)); return out; };
  assert.equal(run(0).length, 1);
  t.update(neutral(), 200);
  assert.equal(run(300).length, 0);
  assert.equal(t.states.brow_furrow.status, 'cooldown');
  t.update(neutral(), 600);
  assert.equal(run(2500).length, 1);
});

test('uses measured timestamps; stale timestamps ignored; gaps reset persistence', () => {
  const t = createEventTracker({});
  t.update(furrow(), 100); t.update(furrow(), 100); t.update(furrow(), 90);
  assert.equal(t.states.brow_furrow.consecutive_frames, 1);
  t.update(furrow(), 200);
  assert.equal(t.update(furrow(), 300).length, 1); // irregular spacing, still 3 frames
  const g = createEventTracker({});
  g.update(furrow(), 0); g.update(furrow(), 33);
  assert.equal(g.update(furrow(), 2000).length, 0);
  assert.throws(() => g.update(furrow(), NaN));
});

test('face disappearance ends the active event and never produces a neutral event', () => {
  const t = createEventTracker({});
  confirmed(t);
  const active = t.states.brow_furrow.active_event;
  assert.ok(active);
  assert.equal(t.update(noFace(), 100).length, 0);
  assert.equal(active.status, 'ended');
  assert.equal(active.end_reason, 'uncertain_or_missing');
  assert.equal(t.states.brow_furrow.status, 'uncertain');
});

test('invalid temporal settings throw', () => {
  assert.throws(() => createEventTracker({ temporal: { persistenceFrames: 0 } }));
  assert.throws(() => createEventTracker({ temporal: { cooldownMs: -1 } }));
});

test('reaction interpretation is tentative and handles ambiguity and unknown', () => {
  const r = interpretReaction([confirmed(createEventTracker({}))]);
  assert.equal(r.certainty, 'tentative');
  assert.equal(r.possible_reaction, 'unknown'); // two hypotheses → no single claim
  assert.ok(r.hypotheses.includes('possible_need_for_clarification'));
  assert.equal(r.requires_user_confirmation, true);
  const none = interpretReaction([]);
  assert.equal(none.possible_reaction, 'unknown'); assert.equal(none.certainty, 'unknown');
  const base = { id: 'x', source: 'mediapipe', status: 'detected' };
  assert.equal(interpretReaction([{ ...base, expression: 'smile' }]).possible_reaction, 'possible_positive_reaction');
  assert.equal(interpretReaction([{ ...base, expression: 'raised_eyebrows', supporting_features: { widened_eyes: false } }]).possible_reaction, 'unknown');
  assert.ok(interpretReaction([{ ...base, expression: 'mouth_opening' }]).hypotheses.length > 1);
});

test('user feedback is stored separately from hypotheses and validated', () => {
  const event = { id: 'e1', source: 'mediapipe', status: 'detected', expression: 'brow_furrow' };
  assert.throws(() => createUserFeedback(event, 'bogus', 1));
  assert.throws(() => createUserFeedback({}, 'confused', 1));
  const fb = createUserFeedback(event, 'confused', 10, 'x'.repeat(2000));
  assert.equal(fb.note.length, 1000);
  assert.equal(fb.label_source, 'user_self_report');
  assert.equal(fb.confirms_hypothesis, true);
  assert.equal(createUserFeedback(event, 'other', 1).confirms_hypothesis, null);
  assert.equal(event.user_feedback, undefined);
});

test('generateLLMContext: structure, confirmation, mismatched feedback, no auto-reprompt', () => {
  const event = { id: 'e1', source: 'mediapipe', status: 'detected', expression: 'brow_furrow', score: 0.6, baseline: 0.02, delta: 0.58, duration_ms: 120, timestamp: 5 };
  const a = generateLLMContext(event, null, { topic: 'recursion' });
  assert.equal(a.observed_expression, 'brow_furrow');
  assert.equal(a.observation.score, 0.6); assert.equal(a.observation.delta, 0.58); assert.equal(a.observation.duration_ms, 120);
  assert.equal(a.user_confirmed, false); assert.equal(a.suggested_action, 'none');
  assert.equal(a.automatic_reprompt_allowed, false);
  const fb = createUserFeedback(event, 'confused', 9);
  const b = generateLLMContext(event, fb);
  assert.equal(b.user_confirmed, true); assert.equal(b.suggested_action, 'offer_simpler_explanation');
  assert.equal(generateLLMContext(event, { ...fb, event_id: 'other' }).user_confirmed, false);
  const empty = generateLLMContext(null, null);
  assert.equal(empty.observed_expression, null); assert.equal(empty.possible_reaction, 'unknown');
  JSON.stringify(b);
});
