import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildProtocol, promptAt, evaluateFrames, framesToCSV, toCSV } from '../multi-expression/experiments.mjs';
import { detectExpressions } from '../multi-expression/detection.mjs';
import { LABELS } from '../multi-expression/config.mjs';
import { blend, expressionOn } from './helpers.mjs';

const frameFor = (label, blendshapes, elapsed = 2000) => {
  const d = detectExpressions(blendshapes);
  return { timestamp: 1, prompted_label: label, segment_elapsed_ms: elapsed, face_present: Boolean(blendshapes),
    raw_blendshapes: d.raw_blendshapes, expressions: d.expressions, fixed_expressions: d.expressions, personalized_expressions: d.expressions };
};

test('protocol covers every label, alternates neutral, and promptAt maps time to segments', () => {
  const p = buildProtocol();
  assert.deepEqual([...new Set(p.map(s => s.label))].sort(), [...LABELS].sort());
  assert.equal(p[0].label, 'neutral');
  assert.equal(p[1].label !== 'neutral', true);
  assert.equal(p.at(-1).label, 'neutral');
  assert.equal(promptAt(p, 0).label, 'neutral');
  assert.equal(promptAt(p, 5500).index, 1);
  assert.equal(promptAt(p, 5500).elapsed_ms, 500);
  assert.equal(promptAt(p, -1), null);
  assert.equal(promptAt(p, p.length * 5000), null);
  assert.throws(() => buildProtocol([], 1, 5000));
  assert.throws(() => buildProtocol(LABELS, 0, 5000));
  assert.throws(() => buildProtocol(LABELS, 1, 100));
});

test('evaluateFrames: precision/recall/confusion matrix, exclusions, prompted-label warning', () => {
  const frames = [
    frameFor('brow_furrow', blend(expressionOn('brow_furrow', 0.6))),   // TP
    frameFor('brow_furrow', blend()),                                    // FN
    frameFor('smile', blend(expressionOn('brow_furrow', 0.6))),         // FP for furrow
    frameFor('neutral', blend()),                                        // TN for furrow, TP neutral
    frameFor('brow_furrow', blend(expressionOn('brow_furrow', 0.6)), 100), // transition → excluded
    frameFor('brow_furrow', null),                                       // missing face → excluded
    { ...frameFor('x', blend()), prompted_label: 'unknown' },             // missing prompt
  ];
  const m = evaluateFrames(frames, { transitionMs: 600 });
  assert.equal(m.label_source, 'prompted_proxy_not_manually_verified');
  assert.deepEqual(m.exclusions, { transition: 1, missing_face: 1, missing_prompt: 1 });
  const f = m.per_expression.brow_furrow;
  assert.deepEqual([f.tp, f.fp, f.fn, f.tn], [1, 1, 1, 1]);
  assert.equal(f.precision, 0.5); assert.equal(f.recall, 0.5);
  assert.deepEqual(f.confusion_matrix.values, [[1, 1], [1, 1]]);
  assert.equal(m.per_expression.neutral.tp, 1);
});

test('evaluateFrames: uncertain predictions are excluded, never counted as detections or neutral', () => {
  const m = evaluateFrames([frameFor('neutral', blend(expressionOn('brow_furrow', 0.15)))], { transitionMs: 0 });
  assert.equal(m.per_expression.brow_furrow.excluded_uncertain, 1);
  assert.equal(m.per_expression.neutral.tp + m.per_expression.neutral.fn, 0);
  assert.equal(m.frames_with_any_uncertain_prediction, 1);
  assert.equal(evaluateFrames([]).per_expression.smile.precision, null);
});

test('CSV export: raw coefficients, scores, fixed and personalized columns; formula injection guarded', () => {
  const frame = frameFor('smile', blend(expressionOn('smile', 0.7)));
  const csv = framesToCSV([frame]);
  const [header, row] = csv.split('\r\n');
  const cols = header.split(',');
  for (const c of ['prompted_label', 'raw_jawOpen', 'raw_mouthSmileLeft', 'smile_score', 'smile_threshold', 'smile_detected', 'smile_fixed_detected', 'smile_personalized_detected', 'smile_personalized_threshold', 'neutral_status']) assert.ok(cols.includes(c), c);
  assert.ok(row.length > 0);
  assert.equal(toCSV([{ a: '=1+1', b: 'x,"y"', c: null }]), "a,b,c\r\n'=1+1,\"x,\"\"y\"\"\",");
});

test('original eyebrow experiment is intact: export columns match pilot CSV and export code unchanged', () => {
  const dir = new URL('.', import.meta.url);
  const current = readFileSync(new URL('../Unspoken_Calibration_Experiment.html', dir), 'utf8').replace(/\r/g, '');
  const original = readFileSync(new URL('./fixtures/original-calibration.html', dir), 'utf8').replace(/\r/g, '');
  const grab = (text, re) => { const m = text.match(re); assert.ok(m, `missing ${re}`); return m[0]; };
  const push = /resultsData\.push\(\{[^}]*\}\)/;
  assert.equal(grab(current, push), grab(original, push));
  const smoothing = /rolling\.(push|shift)[^;]*;/g;
  assert.deepEqual(current.match(smoothing), original.match(smoothing));
  // Columns of a real exported pilot CSV must still be produced by the export code.
  // Fixture holds only the header row of that pilot export (no participant data).
  const csvHeader = readFileSync(new URL('./fixtures/pilot-csv-header.csv', dir), 'utf8').split(/\r?\n/)[0].split(',');
  assert.equal(csvHeader.length, 13);
  for (const h of csvHeader) assert.ok(current.includes(h), `export column ${h} missing`);
  // Default fixed threshold (0.15, as in the pilot data) is the only intended behavioral change.
  assert.ok(current.includes('default 0.15'));
});
