import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { SCHEMA } from '../emotion/schema.mjs';
import { validateModel, predict, inferEvent, extractFeatures, featureNames, withSupplementalNeutral, ENGINEERED_8 } from '../emotion/inference.mjs';
import { SUPPLEMENTAL_IDS, uncertaintyMarginFor, DEFAULT_CONFIG } from '../multi-expression/config.mjs';
import { detectExpressions } from '../multi-expression/detection.mjs';
import { state, tally } from '../training/margin-validation.mjs';

const read = async p => JSON.parse(await readFile(new URL(p, import.meta.url), 'utf8'));
const DIMS = { engineered: 48, native: 312, combined: 360 };

test('feature name contracts: 48 / 312 / 360 with combined = engineered then native', () => {
  for (const [rep, dim] of Object.entries(DIMS)) assert.equal(featureNames(rep, ENGINEERED_8).length, dim);
  assert.equal(featureNames('engineered', SCHEMA.engineered).length, 30, 'legacy 30-feature models remain valid');
  const c = featureNames('combined');
  assert.deepEqual(c.slice(0, 48), featureNames('engineered', ENGINEERED_8).map(n => 'engineered:' + n));
  assert.deepEqual(c.slice(48), featureNames('native').map(n => 'native:' + n));
  assert.deepEqual(ENGINEERED_8.slice(5), SUPPLEMENTAL_IDS);
});

test('bundled classifiers validate, share the dataset hash, and reproduce PyTorch probabilities in JavaScript', async () => {
  const manifest = await read('../emotion/models/manifest.json');
  assert.deepEqual(manifest.models.map(m => m.representation), ['engineered', 'native', 'combined']);
  const hashes = new Set();
  for (const entry of manifest.models) {
    const model = validateModel(await read('../emotion/models/' + entry.file)), parity = await read(`../emotion/models/${entry.id}-parity.json`);
    hashes.add(model.dataset_sha256);
    assert.equal(model.architecture[0], DIMS[model.representation]);
    assert.equal(model.synthetic, false);
    parity.raw_features.forEach((features, i) => predict(model, features).probabilities.forEach((p, j) => assert.ok(Math.abs(p - parity.probabilities[i][j]) < parity.tolerance, `${entry.id} row ${i} class ${j}`)));
  }
  assert.equal(hashes.size, 1);
  assert.ok(manifest.models.some(m => m.id === manifest.selected));
});

test('combined features concatenate engineered then native without reordering', () => {
  const profile = { expressions: Object.fromEntries(ENGINEERED_8.map(k => [k, { mean: .02, std: .01 }])), native_features: Object.fromEntries(SCHEMA.native.map(k => [k, { mean: .02, std: .01 }])) };
  const frames = Array.from({ length: 100 }, (_, i) => ({ elapsed_ms: i * 50, tracking_valid: true, expression_scores: Object.fromEntries(ENGINEERED_8.map((k, j) => [k, .1 + j * .01 + (i % 7) * .001])), blendshapes: Object.fromEntries(SCHEMA.native.map((k, j) => [k, .05 + j * .001 + (i % 5) * .002])) }));
  const e = extractFeatures(frames, { profile }, 'engineered', [2000, 4000], ENGINEERED_8), n = extractFeatures(frames, { profile }, 'native'), c = extractFeatures(frames, { profile }, 'combined');
  assert.equal(e.length, 48); assert.equal(n.length, 312); assert.equal(c.length, 360);
  assert.deepEqual(c, [...e, ...n]);
  assert.ok(c.every(Number.isFinite));
});

test('live supplemental neutral statistics derive exactly from native calibration (mean) with an upper-bound std', () => {
  const native = Object.fromEntries(SCHEMA.native.map(k => [k, { mean: .01, std: .002 }]));
  native.mouthFrownLeft = { mean: .02, std: .004 }; native.mouthFrownRight = { mean: .04, std: .006 };
  const { expressions } = withSupplementalNeutral({ native_features: native, expressions: { smile: { mean: 1, std: 1 } } });
  assert.ok(Math.abs(expressions.frowning.mean - .03) < 1e-12);
  assert.ok(Math.abs(expressions.frowning.std - .005) < 1e-12);
  assert.equal(expressions.smile.mean, 1, 'existing engineered stats are untouched');
});

test('live inference with a 360-feature model uses only past/onset-relative frames, reports latency and confidence', async () => {
  const model = validateModel(await read('../emotion/models/nn_combined.json'));
  const profile = { profile_id: 'p', native_features: Object.fromEntries(SCHEMA.native.map(k => [k, { mean: .01, std: .005 }])), expressions: Object.fromEntries(SCHEMA.engineered.map(k => [k, { mean: .01, std: .005 }])) };
  const raw = Object.fromEntries(SCHEMA.native.map(k => [k, .05]));
  const history = Array.from({ length: 100 }, (_, i) => ({ timestamp: 1000 + i * 30, valid: true, profile_id: 'p', version: 1, raw, expressions: Object.fromEntries(SCHEMA.engineered.map(k => [k, { score: .1 }])) }));
  const event = { detection_start_time: 1500, calibration_version: 1 };
  const early = inferEvent(model, event, history.filter(f => f.timestamp < 2500), profile);
  assert.equal(early.pending, true, 'must wait for enough past evidence');
  const result = inferEvent(model, event, history, profile);
  assert.ok(!result.pending);
  assert.ok(Number.isFinite(result.latency_ms) && result.latency_ms >= 0);
  assert.ok(result.confidence > 0 && result.confidence <= 1);
  assert.equal(result.representation, 'combined');
  assert.equal(result.feature_window.method, 'causal_event_relative');
});

test('expression-specific uncertainty margin: min(0.01, 0.1 x threshold), never wider than before', () => {
  assert.equal(uncertaintyMarginFor(.01), .001);
  assert.equal(uncertaintyMarginFor(.03), .003);
  assert.equal(uncertaintyMarginFor(.16), .01);
  assert.equal(uncertaintyMarginFor(.5), .01);
  assert.equal(uncertaintyMarginFor(null), .01);
  assert.equal(DEFAULT_CONFIG.uncertaintyMargin, .01);
});

test('regression: a 0.01 frowning threshold no longer makes every low score indeterminate', () => {
  assert.equal(state(0, .01, .01), null, 'old fixed margin: a zero score was indeterminate');
  assert.equal(state(0, .01, uncertaintyMarginFor(.01)), false);
  assert.equal(state(.0105, .01, uncertaintyMarginFor(.01)), null, 'scores genuinely at the threshold stay indeterminate');
  assert.equal(state(.02, .01, uncertaintyMarginFor(.01)), true);
  assert.equal(state(NaN, .01, .001), null, 'invalid scores stay indeterminate, never false');
  const frames = [{ face_present: true, phase: 'neutral', prompted_label: null, raw_scores: { frowning: 0 } }, { face_present: true, phase: 'hold', prompted_label: 'frowning', raw_scores: { frowning: .05 } }, { face_present: false, phase: 'neutral', raw_scores: { frowning: 0 } }];
  const t = tally(frames, 'frowning', .01, uncertaintyMarginFor);
  assert.deepEqual([t.negative.false, t.positive.true, t.negative.null], [1, 1, 0], 'faceless frames are ignored, not counted false');
});

test('live detection applies the same margin (threshold-scaled) as retrospective detection', () => {
  const profile = { expressions: { brow_furrow: { valid: true, threshold: .03, mean: .005 } } };
  const near = detectExpressions({ browDownLeft: .0265, browDownRight: .0265 }, profile, { mode: 'personalized' }).expressions.brow_furrow;
  assert.equal(near.status, 'not_detected', '0.0265 is 0.0035 below a 0.03 threshold, outside the 0.003 margin (inside the old fixed 0.01 margin)');
  const inside = detectExpressions({ browDownLeft: .0285, browDownRight: .0285 }, profile, { mode: 'personalized' }).expressions.brow_furrow;
  assert.equal(inside.status, 'uncertain');
});
