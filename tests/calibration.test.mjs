import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTrialProfile, learnExpressionThreshold, partitionFrames, pickThreshold, metricsAt, calibrateBlink, exportProfile, importProfile, validateProfile } from '../multi-expression/calibration.mjs';
import { detectExpressions, calibrateNeutral } from '../multi-expression/detection.mjs';
import { configure, EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { runSynthSession } from './synth.mjs';
import { blend, neutralSamples, expressionOn } from './helpers.mjs';

const full = runSynthSession({ seed: 11, id: 'cal-1' });
const profile = buildTrialProfile({ frames: full.frames, session: full.summary(), expressions: full.schedule.expressions, id: 'p1', name: 'Test profile', now: 1_700_000_000_000 });

test('neutral stage statistics: mean, SD, median, percentiles and valid-frame counts per feature', () => {
  assert.equal(profile.valid, true);
  const f = profile.features.browDownLeft;
  for (const k of ['mean', 'std', 'median', 'p5', 'p50', 'p95', 'count']) assert.ok(Number.isFinite(f[k]), k);
  assert.ok(f.p5 <= f.median && f.median <= f.p95);
  assert.ok(f.count > 250);                       // ~10 s at ~30 fps
  assert.ok(profile.features.eyeBlinkLeft.count > 250);
  const s = profile.expressions.smile;
  assert.ok(Math.abs(s.threshold - Math.max(0.03, s.mean + 3 * Math.max(s.std, 0.01))) < 1e-9);
});

test('neutral stage excludes frames without tracking from the statistics', () => {
  const missing = runSynthSession({ seed: 12, schedule: { trials: 1, expressions: ['smile'] }, faceLossAt: seg => seg.phase === 'neutral' && Math.random() < 0 });
  const frames = missing.frames.map((f, i) => f.phase === 'neutral' && i % 5 === 0 ? { ...f, face_present: false, raw_blendshapes: {} } : f);
  const p = buildTrialProfile({ frames, expressions: ['smile'], id: 'q' });
  const total = frames.filter(f => f.phase === 'neutral').length;
  assert.ok(p.features.jawOpen.count < total && p.features.jawOpen.count > total * 0.7);
});

test('trial-based thresholds are learned for every expression and placed between neutral and trial distributions', () => {
  assert.equal(profile.schema_version, 2);
  for (const id of EXPRESSION_IDS) {
    const t = profile.trial.expressions[id];
    assert.equal(t.status, 'complete', `${id}: ${t.reasons}`);
    assert.equal(t.method, 'trial_f1');
    assert.ok(t.threshold > t.negative_stats.p95 && t.threshold < t.positive_stats.p5 + 0.3, id);
    assert.ok(t.selection.f1 > 0.95, id);
    assert.equal(t.positive_trials, 3);
    assert.equal(t.cross_validation.method, 'leave_one_round_out');
    assert.equal(t.cross_validation.folds.length, 3);
    assert.ok(t.neutral_threshold !== null);
  }
  assert.equal(profile.trial.blink.status, 'complete');
  assert.deepEqual(profile.trial.trial_counts, { blink: 3, brow_furrow: 3, smile: 3, raised_eyebrows: 3, squint: 3, mouth_opening: 3 });
  assert.equal(profile.trial.quality.overall, 'complete');
});

test('squint learning uses blink trials as negatives', () => {
  const g = configure().guided, { positives, negatives } = partitionFrames(full.frames, 'squint', g);
  assert.ok(positives.length > 100);
  assert.ok(negatives.some(n => n.blink));
  const noBlink = partitionFrames(full.frames, 'smile', g).negatives.filter(n => n.blink);
  assert.ok(noBlink.length > 0);                  // blink frames are negatives for other expressions too
  assert.equal(partitionFrames(full.frames, 'squint', g).negatives.every(n => Number.isFinite(n.score)), true);
  // Other expressions' hold frames are in neither class.
  const other = full.frames.filter(f => f.phase === 'hold' && f.prompted_label === 'smile').length;
  assert.ok(other > 0);
  const neg = negatives.length + positives.length, all = full.frames.filter(f => f.face_present).length;
  assert.ok(neg < all);
});

test('threshold selection maximizes F1 and is the middle of a tied plateau', () => {
  const g = configure().guided;
  const pos = [0.5, 0.55, 0.6].map(score => ({ score })), neg = [0.0, 0.05, 0.1].map(score => ({ score }));
  const best = pickThreshold(pos, neg, g);
  assert.equal(best.f1, 1);
  assert.ok(best.threshold >= 0.1 && best.threshold < 0.5);
  assert.ok(Math.abs(best.threshold - 0.3) <= 0.02);  // middle of plateau (0.10..0.49)
  const m = metricsAt(pos, neg, 0.52);
  assert.equal(m.tp, 2); assert.equal(m.fn, 1); assert.equal(m.fp, 0);
});

test('splitting is trial-level: cross-validation folds are rounds, never random frames', () => {
  const t = profile.trial.expressions.smile.cross_validation;
  assert.deepEqual(t.folds.map(f => f.held_out_round), [1, 2, 3]);
  assert.match(t.note, /Not independent test/);
  const g = configure().guided, { positives } = partitionFrames(full.frames, 'smile', g);
  const byTrial = new Map(); for (const p of positives) byTrial.set(p.trial_id, new Set([...(byTrial.get(p.trial_id) ?? []), p.fold]));
  for (const folds of byTrial.values()) assert.equal(folds.size, 1);   // every frame of a trial lives in a single fold
});

test('insufficient calibration data keeps the neutral-baseline threshold and reports provisional', () => {
  const sparse = full.frames.filter(f => !(f.prompted_label === 'smile' && f.phase === 'hold' && f.trial > 1));
  const p = buildTrialProfile({ frames: sparse, expressions: full.schedule.expressions, id: 'sparse' });
  const smile = p.trial.expressions.smile;
  assert.equal(smile.status, 'provisional');
  assert.ok(smile.reasons.includes('insufficient_positive_trials'));
  assert.equal(smile.method, 'neutral_baseline_fallback');
  assert.equal(smile.threshold, p.expressions.smile.threshold);
  assert.equal(p.trial.quality.overall, 'provisional');
  assert.deepEqual(p.trial.quality.provisional, ['smile']);
});

test('poor separation (user never actually performed the expression) is provisional, not trusted', () => {
  const flat = full.frames.map(f => f.phase === 'hold' && f.prompted_label === 'brow_furrow' ? { ...f, raw_blendshapes: blend({}, 0.02) } : f);
  const e = learnExpressionThreshold(flat, 'brow_furrow', profile.expressions.brow_furrow, {});
  assert.equal(e.status, 'provisional');
  assert.ok(e.reasons.includes('poor_separation'));
  assert.equal(e.threshold, profile.expressions.brow_furrow.threshold);
});

test('no data and no neutral fallback is pending, never a fabricated threshold', () => {
  const e = learnExpressionThreshold([], 'smile', null, {});
  assert.equal(e.status, 'pending'); assert.equal(e.threshold, null);
  const none = buildTrialProfile({ frames: [], expressions: [], id: 'none' });
  assert.equal(none.valid, false); assert.equal(none.trial.quality.overall, 'incomplete');
  assert.equal(detectExpressions(blend(expressionOn('smile', 0.9)), none, { mode: 'trial' }).expressions.smile.status, 'uncertain');
});

test('blink calibration reports detection per blink trial and keeps provisional defaults without trials', () => {
  const b = calibrateBlink(full.frames, {});
  assert.equal(b.trials, 3); assert.equal(b.trials_with_blink, 3); assert.equal(b.status, 'complete');
  assert.ok(b.config.onsetThreshold > b.config.offsetThreshold);
  const none = calibrateBlink(full.frames.filter(f => f.prompted_label !== 'blink'), {});
  assert.equal(none.status, 'provisional'); assert.ok(none.reasons.includes('insufficient_blink_trials'));
});

test('trial-based detection uses learned thresholds, reports its method, and differs from neutral-only', () => {
  const d = detectExpressions(blend(expressionOn('smile', 0.6)), profile, { mode: 'trial' });
  assert.equal(d.calibration_method, 'trial_based');
  assert.equal(d.expressions.smile.threshold, profile.trial.expressions.smile.threshold);
  assert.equal(d.expressions.smile.threshold_status, 'complete');
  assert.equal(d.expressions.smile.status, 'detected');
  const n = detectExpressions(blend(), profile, { mode: 'personalized' });
  assert.equal(n.calibration_method, 'neutral_only'); assert.equal(n.expressions.smile.threshold, profile.expressions.smile.threshold);
  assert.equal(detectExpressions(blend(), profile, { mode: 'fixed' }).calibration_method, 'fixed');
  assert.equal(detectExpressions(blend(), null, { mode: 'trial' }).expressions.smile.status, 'uncertain');
});

test('recalibrating one expression creates a new profile and leaves the parent and other expressions untouched', () => {
  const rerun = runSynthSession({ seed: 21, id: 'recal-1', amp: 0.8, schedule: { neutralMs: 0, expressions: ['smile'] } });
  const parentSnapshot = JSON.stringify(profile);
  const child = buildTrialProfile({ frames: rerun.frames, session: rerun.summary(), expressions: ['smile'], parent: profile, id: 'p2' });
  assert.equal(JSON.stringify(profile), parentSnapshot);                        // parent not mutated
  assert.equal(child.parent_profile_id, 'p1'); assert.notEqual(child.profile_id, profile.profile_id);
  assert.equal(child.trial.expressions.brow_furrow.threshold, profile.trial.expressions.brow_furrow.threshold);
  assert.equal(child.trial.expressions.smile.status, 'complete');
  assert.deepEqual(child.trial.session_ids, ['cal-1', 'recal-1']);
  assert.equal(child.trial.history.length, 2);
  assert.equal(child.expressions.smile.threshold, profile.expressions.smile.threshold); // neutral stats retained
});

test('profile export/import round-trips, validates, and never overwrites an existing id', () => {
  const text = exportProfile(profile, 1);
  const parsed = JSON.parse(text);
  assert.equal(parsed.format, 'unspoken.calibration_profile');
  const copy = importProfile(text, { existingIds: [], now: 5 });
  assert.equal(copy.profile_id, 'p1'); assert.equal(copy.trial.expressions.smile.threshold, profile.trial.expressions.smile.threshold);
  assert.equal(copy.imported, true);
  const dup = importProfile(text, { existingIds: ['p1'] });
  assert.equal(dup.profile_id, 'p1-imported-1');
  assert.equal(importProfile(text, { existingIds: ['p1', 'p1-imported-1'] }).profile_id, 'p1-imported-2');
  const raw = importProfile(JSON.stringify(profile), { existingIds: [] });     // bare profile JSON also accepted
  assert.equal(raw.profile_id, 'p1');
  assert.deepEqual(validateProfile(profile), []);
});

test('legacy neutral-only (v1) profiles import and still work; malformed profiles are rejected', () => {
  const v1 = calibrateNeutral(neutralSamples(10000), { calibration: { durationMs: 10000 } });
  assert.equal(v1.schema_version, 1);
  const imported = importProfile(JSON.stringify(v1), { now: 7 });
  assert.equal(imported.trial, undefined);
  assert.equal(detectExpressions(blend(), imported, { mode: 'personalized' }).expressions.smile.threshold, v1.expressions.smile.threshold);
  assert.throws(() => importProfile('not json'), /not valid JSON/);
  assert.throws(() => importProfile('{}'), /Invalid calibration profile/);
  assert.throws(() => importProfile(JSON.stringify({ ...profile, schema_version: 9 })), /unsupported_schema_version/);
  const bad = JSON.parse(JSON.stringify(profile)); bad.trial.expressions.smile.threshold = 7;
  assert.throws(() => importProfile(JSON.stringify(bad)), /invalid_trial_threshold_smile/);
  const bad2 = JSON.parse(JSON.stringify(profile)); bad2.expressions.smile.threshold = 'x';
  assert.throws(() => importProfile(JSON.stringify(bad2)), /invalid_neutral_stats_smile/);
  assert.throws(() => importProfile(null));
});
