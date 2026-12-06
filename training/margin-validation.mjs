// Validates the expression-specific indeterminate margin on the guided supplemental calibration recordings only
// (never on emotion trials). Usage: node training/margin-validation.mjs angle1.json angle2.json out.json
import { readFile, writeFile } from 'node:fs/promises';
import { SUPPLEMENTAL_IDS, uncertaintyMarginFor, DEFAULT_CONFIG } from '../multi-expression/config.mjs';

export function state(score, threshold, margin) { return !Number.isFinite(score) ? null : Math.abs(score - threshold) <= margin + Number.EPSILON ? null : score > threshold; }
export function tally(frames, id, threshold, marginFn) {
  const out = { positive: { true: 0, false: 0, null: 0 }, negative: { true: 0, false: 0, null: 0 } };
  for (const f of frames) {
    if (!f.face_present || !Number.isFinite(f.raw_scores?.[id])) continue;
    const positive = f.prompted_label === id && f.phase === 'hold', negative = f.phase === 'neutral' || (f.phase === 'hold' && f.prompted_label !== id);
    if (!positive && !negative) continue;
    out[positive ? 'positive' : 'negative'][String(state(f.raw_scores[id], threshold, marginFn(threshold)))]++;
  }
  const { positive: p, negative: n } = out;
  return { ...out, sensitivity_determinate: p.true / Math.max(1, p.true + p.false), specificity_determinate: n.false / Math.max(1, n.true + n.false), indeterminate_fraction: (p.null + n.null) / Math.max(1, p.true + p.false + p.null + n.true + n.false + n.null) };
}
export function validate(profiles) {
  const result = {};
  for (const p of profiles) {
    const frames = p.recordings.flat();
    result[p.camera_angle] = Object.fromEntries(SUPPLEMENTAL_IDS.map(id => {
      const threshold = p.expressions[id].threshold;
      return [id, { threshold, old_fixed_margin: { margin: DEFAULT_CONFIG.uncertaintyMargin, ...tally(frames, id, threshold, () => DEFAULT_CONFIG.uncertaintyMargin) },
        expression_specific_margin: { margin: uncertaintyMarginFor(threshold, p.settings), ...tally(frames, id, threshold, t => uncertaintyMarginFor(t, p.settings)) } }];
    }));
  }
  return result;
}
if (process.argv[1]?.endsWith('margin-validation.mjs')) {
  const [a, b, out] = process.argv.slice(2);
  const profiles = await Promise.all([a, b].map(async p => JSON.parse((await readFile(p, 'utf8')).replace(/^﻿/, ''))));
  const result = { note: 'Guided calibration recordings only; emotion trials were not used. Margin = min(0.01, 0.1 x personalized threshold).', result: validate(profiles) };
  await writeFile(out, JSON.stringify(result, null, 2));
  for (const [angle, ex] of Object.entries(result.result)) for (const [id, r] of Object.entries(ex)) {
    const f = x => `pos T/F/N ${x.positive.true}/${x.positive.false}/${x.positive.null} neg T/F/N ${x.negative.true}/${x.negative.false}/${x.negative.null} sens ${x.sensitivity_determinate.toFixed(3)} spec ${x.specificity_determinate.toFixed(3)}`;
    console.log(`${angle} ${id} thr ${r.threshold.toFixed(3)}\n  old  m=${r.old_fixed_margin.margin}: ${f(r.old_fixed_margin)}\n  new  m=${r.expression_specific_margin.margin.toFixed(4)}: ${f(r.expression_specific_margin)}`);
  }
}
