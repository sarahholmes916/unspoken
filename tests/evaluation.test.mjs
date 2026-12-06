import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluateRecording, replayDetectors, METHODS } from '../multi-expression/evaluation.mjs';
import { buildTrialProfile } from '../multi-expression/calibration.mjs';
import { EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { runSynthSession } from './synth.mjs';

// All data below is SYNTHETIC and only exercises code paths; it says nothing about real performance.
const cal = runSynthSession({ seed: 11, id: 'cal-1' });
const profile = buildTrialProfile({ frames: cal.frames, session: cal.summary(), expressions: cal.schedule.expressions, id: 'p1' });
const test1 = runSynthSession({ seed: 31, id: 'test-1', purpose: 'test', schedule: { neutralMs: 5000 } });
const result = evaluateRecording(test1.frames, profile, { session: test1.summary() });

test('a new test session is flagged independent; replaying the calibration session is not', () => {
  assert.equal(result.evaluation_kind, 'independent_test'); assert.equal(result.independent_test, true);
  const again = evaluateRecording(cal.frames, profile, { session: cal.summary() });
  assert.equal(again.independent_test, false); assert.equal(again.evaluation_kind, 'in_sample_calibration_data'); assert.match(again.warning, /NOT an independent test/);
  const sameIdTest = evaluateRecording(cal.frames, profile, { session: { ...cal.summary(), purpose: 'test' } });
  assert.equal(sameIdTest.independent_test, false);                      // reusing a calibration session id never counts as independent
  assert.equal(result.label_source, 'prompted_proxy_not_manually_verified');
});

test('fixed, neutral-only and trial-based detectors are all evaluated on the same recording', () => {
  assert.deepEqual(Object.keys(result.methods), METHODS.map(m => m.key));
  for (const m of Object.values(result.methods)) assert.equal(m.available, true);
  assert.equal(result.total_frames, test1.frames.length);
});

test('frame-level metrics: precision, recall, F1, false-positive rate, confusion matrix', () => {
  const m = result.methods.trial_based.frame_level.trimmed;
  for (const id of EXPRESSION_IDS) {
    const e = m[id];
    for (const k of ['precision', 'recall', 'f1', 'false_positive_rate']) assert.ok(Number.isFinite(e[k]), `${id}.${k}`);
    assert.ok(e.f1 > 0.9, `${id} f1 ${e.f1}`);
    assert.deepEqual(e.confusion_matrix.values, [[e.tn, e.fp], [e.fn, e.tp]]);
    assert.ok(e.tp > 50 && e.tn > 500);
  }
});

test('trimming removes transition frames and reports how many; untrimmed metrics are always retained', () => {
  const t = result.methods.trial_based.frame_level;
  const rt = t.trimmed.smile.removed_frames, ru = t.untrimmed.smile.removed_frames;
  assert.ok(rt.transition > 0 && rt.ready_phase > 0);
  assert.equal(ru.transition, 0); assert.equal(ru.ready_phase, 0);
  assert.ok(t.untrimmed.smile.evaluated_frames > t.trimmed.smile.evaluated_frames);
  assert.ok(t.untrimmed.smile.recall <= t.trimmed.smile.recall + 1e-9);      // onset frames are misses when untrimmed
});

test('trial-level detection, latency and clean rest windows', () => {
  const tl = result.methods.trial_based.trial_level;
  for (const id of ['blink', ...EXPRESSION_IDS]) {
    assert.equal(tl.per_prompt[id].trials, 3, id);
    assert.equal(tl.per_prompt[id].correct, 3, `${id} trial accuracy`);
    if (id !== 'blink') assert.ok(tl.per_prompt[id].median_latency_ms >= 0 && tl.per_prompt[id].median_latency_ms < 2000, id);
  }
  assert.equal(tl.expression_trial_accuracy, 1);
  assert.ok(tl.per_prompt.neutral.trials >= 18);
  assert.equal(tl.rest_window_clean_rate, 1);
});

test('blink-versus-squint confusion: blinks are blink-only, squints are squint-only', () => {
  const bs = result.methods.trial_based.trial_level.blink_vs_squint;
  assert.deepEqual(bs.columns, ['blink_only', 'squint_only', 'both', 'neither']);
  assert.deepEqual(bs.values[0], [3, 0, 0, 0]);   // blink trials: never a squint event
  assert.deepEqual(bs.values[1], [0, 3, 0, 0]);   // squint trials: never a blink event
  assert.ok(result.methods.fixed.trial_level.blink_vs_squint.values[0][1] === 0);   // fixed thresholds also don't squint on blinks (blink suppression)
});

test('expression confusion matrix is multi-label with a none column', () => {
  const c = result.methods.trial_based.trial_level.expression_confusion;
  assert.equal(c.rows[0], 'neutral'); assert.equal(c.columns.at(-1), 'none');
  const smileRow = c.values[c.rows.indexOf('smile')], col = k => c.columns.indexOf(k);
  assert.equal(smileRow[col('smile')], 3); assert.equal(smileRow[col('none')], 0);
});

test('methods genuinely differ for a user with weak expressions (synthetic)', () => {
  const weakCal = runSynthSession({ seed: 41, id: 'weak-cal', amp: 0.16, squintAmp: 0.16, schedule: { trials: 3 } });
  const weakProfile = buildTrialProfile({ frames: weakCal.frames, session: weakCal.summary(), expressions: weakCal.schedule.expressions, id: 'weak' });
  const weakTest = runSynthSession({ seed: 42, id: 'weak-test', purpose: 'test', amp: 0.16, squintAmp: 0.16, schedule: { neutralMs: 5000 } });
  const r = evaluateRecording(weakTest.frames, weakProfile, { session: weakTest.summary() });
  const recall = k => r.methods[k].frame_level.trimmed.smile.recall;
  assert.ok(recall('fixed') < 0.2, `fixed recall ${recall('fixed')}`);          // fixed smile threshold 0.25 > 0.16
  assert.ok(recall('trial_based') > 0.8, `trial recall ${recall('trial_based')}`);
  assert.equal(weakProfile.trial.expressions.smile.status, 'complete');
});

test('trial-based method is unavailable (not silently substituted) when the profile has no trial data', () => {
  const neutralOnly = { ...profile }; delete neutralOnly.trial;
  const r = evaluateRecording(test1.frames, neutralOnly, { session: test1.summary() });
  assert.equal(r.methods.trial_based.available, false);
  assert.equal(r.methods.neutral_only.available, true);
  const none = evaluateRecording(test1.frames, null, { session: test1.summary() });
  assert.equal(none.methods.fixed.available, true); assert.equal(none.methods.neutral_only.available, false);
});

test('tracking loss lowers evaluated frames but never creates detections or neutral labels', () => {
  const lossy = runSynthSession({ seed: 51, id: 'lossy', purpose: 'test', schedule: { neutralMs: 5000 }, faceLossAt: (seg, el) => seg.phase === 'hold' && el % 700 < 250 });
  const r = evaluateRecording(lossy.frames, profile, { session: lossy.summary() });
  const e = r.methods.trial_based.frame_level.trimmed.smile;
  assert.ok(e.removed_frames.missing_face > 0);
  assert.ok(e.fp === 0 || e.false_positive_rate < 0.01);
});

test('replay is deterministic and reuses live event logic (persistence + cooldown)', () => {
  const a = replayDetectors(test1.frames, profile, 'trial'), b = replayDetectors(test1.frames, profile, 'trial');
  assert.deepEqual(a.events.map(e => [e.expression, e.timestamp]), b.events.map(e => [e.expression, e.timestamp]));
  const ids = a.events.map(e => e.id); assert.equal(new Set(ids).size, ids.length);
  assert.ok(a.events.every(e => e.calibration_method === 'trial_based' && e.reaction_eligible === true));
  assert.ok(a.blinkEvents.every(e => e.reaction_eligible === false));
});
