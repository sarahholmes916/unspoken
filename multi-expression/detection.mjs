import { SCHEMA } from '../emotion/schema.mjs';
import { EXPRESSIONS, EXPRESSION_IDS, FEATURES, configure, uncertaintyMarginFor } from './config.mjs';

export const METHOD_NAMES = Object.freeze({ fixed: 'fixed', personalized: 'neutral_only', trial: 'trial_based', adaptive: 'adaptive_personalized' });
export const validScore = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
// Keep all supplied categories, including unused features. Invalid values become explicit nulls.
export function extractBlendshapes(input) {
  const categories = input?.categories ?? input;
  const entries = Array.isArray(categories)
    ? categories.filter(c => typeof c?.categoryName === 'string').map(c => [c.categoryName, c.score])
    : Object.entries(categories && typeof categories === 'object' ? categories : {});
  return Object.fromEntries(entries.map(([key, value]) => [key, validScore(value) ? value : null]));
}
export function scoreExpression(raw, expression) {
  const { features, weights } = EXPRESSIONS[expression];
  if (features.some(key => !validScore(raw[key]))) return null;
  return features.reduce((score, key, i) => score + raw[key] * weights[i], 0);
}
// Linear-interpolated percentile of an array of numbers (q in [0, 1]); null when empty.
export function percentile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b), pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}
export function describeDistribution(values) {
  const v = values.filter(validScore);
  if (!v.length) return { count: 0, mean: null, std: null, median: null, p5: null, p50: null, p95: null };
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const std = Math.sqrt(v.reduce((a, x) => a + (x - mean) ** 2, 0) / v.length);
  return { count: v.length, mean, std, median: percentile(v, 0.5), p5: percentile(v, 0.05), p50: percentile(v, 0.5), p95: percentile(v, 0.95) };
}
export function statistics(values, options) {
  const samples = values.filter(validScore);
  if (!samples.length) return { count: 0, mean: null, std: null, threshold: null, valid: false, reasons: ['missing_samples'] };
  const mean = samples.reduce((sum, x) => sum + x, 0) / samples.length;
  const std = Math.sqrt(samples.reduce((sum, x) => sum + (x - mean) ** 2, 0) / samples.length);
  const rawThreshold = mean + options.sigmaMultiplier * std;
  const safeguarded = Math.max(options.minThreshold, mean + options.sigmaMultiplier * Math.max(std, options.stdFloor));
  const reasons = [];
  if (samples.length < options.minSamples) reasons.push('insufficient_samples');
  if (std > options.maxStd) reasons.push('noisy_neutral');
  if (mean > options.maxMean) reasons.push('high_neutral_baseline');
  if (safeguarded > options.maxThreshold) reasons.push('threshold_saturated');
  return { count: samples.length, mean, std, median: percentile(samples, 0.5), p5: percentile(samples, 0.05), p50: percentile(samples, 0.5), p95: percentile(samples, 0.95), raw_threshold: rawThreshold,
    threshold: Math.min(options.maxThreshold, safeguarded), valid: !reasons.length, reasons };
}
// Samples are {timestamp: epoch milliseconds, blendshapes: categories or a score map}.
export function calibrateNeutral(samples, overrides = {}) {
  const config = configure(overrides), options = config.calibration;
  const rows = samples.map(s => ({ timestamp: s.timestamp, raw: extractBlendshapes(s.blendshapes) }));
  function summarize(values) {
    const usable = values.filter(row => validScore(row.value) && Number.isFinite(row.timestamp));
    const summary = statistics(usable.map(row => row.value), options);
    const times = usable.map(row => row.timestamp);
    summary.coverage_ms = times.length ? Math.max(...times) - Math.min(...times) : 0;
    if (summary.coverage_ms < options.durationMs * options.minCoverage) summary.reasons.push('insufficient_time_coverage');
    summary.valid = !summary.reasons.length;
    return summary;
  }
  const features = Object.fromEntries(FEATURES.map(key => [key, summarize(rows.map(r => ({ timestamp: r.timestamp, value: r.raw[key] })))]));
  const expressions = Object.fromEntries(EXPRESSION_IDS.map(id => {
    const stat = summarize(rows.map(r => ({ timestamp: r.timestamp, value: scoreExpression(r.raw, id) })));
    if (EXPRESSIONS[id].features.some(key => !features[key].valid)) stat.reasons.push('invalid_feature_calibration');
    stat.valid = !stat.reasons.length;
    return [id, stat];
  }));
  return { schema_version: 1, created_at: rows.at(-1)?.timestamp ?? null, sample_count: rows.length,
    options: { ...options }, native_features:Object.fromEntries(SCHEMA.native.map(key=>[key,summarize(rows.map(r=>({timestamp:r.timestamp,value:r.raw[key]})))])), features, expressions, valid: Object.values(expressions).every(e => e.valid) };
}

export function detectExpressions(blendshapes, calibrationProfile = null, options = {}) {
  const config = configure(options), mode = options.mode ?? 'fixed', raw = extractBlendshapes(blendshapes);
  if (!['fixed', 'personalized', 'trial', 'adaptive'].includes(mode)) throw new Error('Unknown threshold mode');
  const expressions = Object.fromEntries(EXPRESSION_IDS.map(id => {
    const score = scoreExpression(raw, id), calibrated = calibrationProfile?.expressions?.[id];
    const trialCal = calibrationProfile?.trial?.expressions?.[id];
    const trialUsable = validScore(trialCal?.threshold) && trialCal.status !== 'pending';
    const threshold = mode === 'adaptive' ? (options.adaptiveThresholds?.[id] ?? null) : mode === 'fixed' ? config.fixedThresholds[id]
      : mode === 'trial' ? (trialUsable ? trialCal.threshold : null)
      : calibrated?.valid ? calibrated.threshold : null;
    const thresholdStatus = mode === 'fixed' ? 'fixed' : mode === 'trial' ? (trialUsable ? trialCal.status : 'unavailable') : calibrated?.valid ? 'complete' : 'unavailable';
    const baseline = calibrated?.valid ? calibrated.mean : null;
    let status = 'uncertain', reason = null;
    if (score === null) reason = 'missing_or_invalid_features';
    else if (!validScore(threshold)) reason = 'calibration_unavailable';
    else if (Math.abs(score - threshold) <= uncertaintyMarginFor(threshold, config) + Number.EPSILON) reason = 'near_threshold';
    else status = score > threshold ? 'detected' : 'not_detected';
    return [id, { score, threshold, personalized_threshold: calibrated?.valid ? calibrated.threshold : null,
      trial_threshold: trialUsable ? trialCal.threshold : null, threshold_status: thresholdStatus,
      calibration_method: METHOD_NAMES[mode], baseline, delta: score !== null && baseline !== null ? score - baseline : null,
      detected: status === 'uncertain' ? null : status === 'detected', status, reason }];
  }));
  const values = Object.values(expressions), anyDetected = values.some(e => e.detected === true);
  const allKnown = values.every(e => e.detected !== null);
  const margin = values.every(e => e.score !== null && e.threshold !== null)
    ? Math.min(...values.map(e => e.threshold - e.score)) : null;
  const neutralStatus = anyDetected ? 'not_detected' : allKnown ? 'detected' : 'uncertain';
  expressions.neutral = { score: margin, threshold: config.uncertaintyMargin, baseline: null, delta: null,
    personalized_threshold: null, detected: neutralStatus === 'uncertain' ? null : neutralStatus === 'detected',
    status: neutralStatus, reason: neutralStatus === 'uncertain' ? 'incomplete_or_borderline_evidence' : null };
  const wide = [raw.eyeWideLeft, raw.eyeWideRight];
  return { mode, calibration_method: METHOD_NAMES[mode], raw_blendshapes: raw, expressions,
    quality: allKnown ? 'usable' : 'uncertain',
    supporting_features: { widened_eyes: wide.every(validScore) ? wide.every(v => v > config.eyeWideThreshold) : null } };
}
