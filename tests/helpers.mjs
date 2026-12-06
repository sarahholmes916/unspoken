import { EXPRESSIONS, FEATURES } from '../multi-expression/config.mjs';
// Synthetic blendshape map: all features at `base`, with overrides.
export function blend(overrides = {}, base = 0.02) {
  const out = Object.fromEntries(FEATURES.map(k => [k, base]));
  return { ...out, ...overrides };
}
export function expressionOn(id, value) {
  return Object.fromEntries(EXPRESSIONS[id].features.map(k => [k, value]));
}
// Neutral calibration samples at ~30 fps for `ms` milliseconds with small deterministic jitter.
export function neutralSamples(ms = 5000, t0 = 1_000_000) {
  const samples = [];
  for (let t = 0, i = 0; t <= ms; t += 33, i++) samples.push({ timestamp: t0 + t, blendshapes: blend({}, 0.02 + 0.004 * Math.sin(i)) });
  return samples;
}
