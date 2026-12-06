import test from 'node:test';
import assert from 'node:assert/strict';
import { extractBlendshapes, scoreExpression, calibrateNeutral, detectExpressions } from '../multi-expression/detection.mjs';
import { EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { blend, expressionOn, neutralSamples } from './helpers.mjs';

test('extractBlendshapes accepts MediaPipe categories and score maps; invalid values become null', () => {
  const fromCats = extractBlendshapes([{ categoryName: 'jawOpen', score: 0.4 }, { categoryName: 'x', score: NaN }, { score: 1 }]);
  assert.deepEqual(fromCats, { jawOpen: 0.4, x: null });
  assert.deepEqual(extractBlendshapes({ categories: [{ categoryName: 'a', score: 2 }] }), { a: null });
  assert.deepEqual(extractBlendshapes({ jawOpen: '0.5', browInnerUp: 0.2 }), { jawOpen: null, browInnerUp: 0.2 });
  assert.deepEqual(extractBlendshapes(null), {});
  assert.deepEqual(extractBlendshapes(undefined), {});
});

test('scoreExpression is a weighted mean and null when any feature is missing', () => {
  assert.ok(Math.abs(scoreExpression(blend({ browDownLeft: 0.4, browDownRight: 0.2 }), 'brow_furrow') - 0.3) < 1e-12);
  assert.ok(Math.abs(scoreExpression(blend({ mouthSmileLeft: 1, mouthSmileRight: 1, cheekSquintLeft: 0, cheekSquintRight: 0 }), 'smile') - 0.7) < 1e-12);
  const missing = blend(); delete missing.eyeSquintLeft;
  assert.equal(scoreExpression(missing, 'squint'), null);
  assert.equal(scoreExpression({}, 'mouth_opening'), null);
});

test('fixed thresholds detect single and simultaneous expressions', () => {
  const d = detectExpressions(blend({ ...expressionOn('brow_furrow', 0.6), ...expressionOn('smile', 0.7) }));
  assert.equal(d.expressions.brow_furrow.status, 'detected');
  assert.equal(d.expressions.smile.status, 'detected');
  assert.equal(d.expressions.raised_eyebrows.status, 'not_detected');
  assert.equal(d.expressions.neutral.status, 'not_detected');
  assert.equal(d.raw_blendshapes.browDownLeft, 0.6); // raw preserved
});

test('neutral frame is detected neutral; borderline score is uncertain', () => {
  assert.equal(detectExpressions(blend()).expressions.neutral.status, 'detected');
  const border = detectExpressions(blend(expressionOn('brow_furrow', 0.15)));
  assert.equal(border.expressions.brow_furrow.status, 'uncertain');
  assert.equal(border.expressions.neutral.status, 'uncertain');
});

test('missing face is never neutral', () => {
  for (const input of [null, undefined, {}, []]) {
    const d = detectExpressions(input);
    assert.equal(d.expressions.neutral.status, 'uncertain');
    assert.equal(d.expressions.neutral.detected, null);
    for (const id of EXPRESSION_IDS) { assert.equal(d.expressions[id].detected, null); assert.equal(d.expressions[id].score, null); }
    assert.equal(d.quality, 'uncertain');
  }
});

test('unknown threshold mode throws', () => {
  assert.throws(() => detectExpressions(blend(), null, { mode: 'bogus' }));
});

test('calibration: mean + 3 SD, baseline-relative delta, personalized mode', () => {
  const profile = calibrateNeutral(neutralSamples());
  assert.equal(profile.valid, true, JSON.stringify(profile.expressions.brow_furrow.reasons));
  const bf = profile.expressions.brow_furrow;
  assert.ok(bf.mean > 0.01 && bf.mean < 0.03);
  assert.ok(bf.std > 0.001);
  assert.ok(Math.abs(bf.threshold - Math.max(0.03, bf.mean + 3 * Math.max(bf.std, 0.01))) < 1e-9);
  const d = detectExpressions(blend(expressionOn('brow_furrow', 0.5)), profile, { mode: 'personalized' });
  assert.equal(d.expressions.brow_furrow.status, 'detected');
  assert.ok(Math.abs(d.expressions.brow_furrow.delta - (0.5 - bf.mean)) < 1e-9);
  assert.equal(d.expressions.brow_furrow.threshold, bf.threshold);
});

test('calibration safeguards: low-variance floor, short, noisy, empty and no-face data', () => {
  const flat = neutralSamples().map(s => ({ ...s, blendshapes: blend({}, 0.0) }));
  const p = calibrateNeutral(flat);
  assert.equal(p.expressions.smile.std, 0);
  assert.ok(p.expressions.smile.threshold >= 0.03);
  const short = calibrateNeutral(neutralSamples(1000));
  assert.equal(short.valid, false);
  assert.ok(short.expressions.smile.reasons.includes('insufficient_time_coverage'));
  const noisy = neutralSamples().map((s, i) => ({ ...s, blendshapes: blend({}, i % 2 ? 0.0 : 0.6) }));
  assert.ok(calibrateNeutral(noisy).expressions.squint.reasons.includes('noisy_neutral'));
  const empty = calibrateNeutral([]);
  assert.equal(empty.valid, false);
  assert.ok(empty.expressions.squint.reasons.includes('missing_samples'));
  assert.equal(calibrateNeutral(neutralSamples().map(s => ({ ...s, blendshapes: null }))).valid, false);
});

test('personalized mode without valid calibration stays uncertain; fixed mode still works', () => {
  const frame = blend(expressionOn('smile', 0.8));
  assert.equal(detectExpressions(frame, null, { mode: 'personalized' }).expressions.smile.status, 'uncertain');
  assert.equal(detectExpressions(frame, calibrateNeutral([]), { mode: 'personalized' }).expressions.smile.reason, 'calibration_unavailable');
  assert.equal(detectExpressions(frame, null, { mode: 'fixed' }).expressions.smile.status, 'detected');
});
