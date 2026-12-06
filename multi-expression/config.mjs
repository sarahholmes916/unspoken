// Unitless movement coefficients; defaults are exploratory, not validated emotion cutoffs.
export const SUPPLEMENTAL_IDS = ['frowning', 'lip_pressing', 'eye_widening'];
export const EXPRESSIONS = Object.freeze({
  frowning: { name: 'Frowning', features: ['mouthFrownLeft', 'mouthFrownRight'], weights: [.5,.5] },
  lip_pressing: { name: 'Lip pressing', features: ['mouthPressLeft', 'mouthPressRight'], weights: [.5,.5] },
  eye_widening: { name: 'Eye widening', features: ['eyeWideLeft', 'eyeWideRight'], weights: [.5,.5] },
  brow_furrow: { name: 'Brow furrow', features: ['browDownLeft', 'browDownRight'], weights: [0.5, 0.5] },
  smile: { name: 'Smile', features: ['mouthSmileLeft', 'mouthSmileRight', 'cheekSquintLeft', 'cheekSquintRight'], weights: [0.35, 0.35, 0.15, 0.15] },
  raised_eyebrows: { name: 'Raised eyebrows', features: ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'], weights: [1/3, 1/3, 1/3] },
  squint: { name: 'Eye squint', features: ['eyeSquintLeft', 'eyeSquintRight'], weights: [0.5, 0.5] },
  mouth_opening: { name: 'Mouth opening', features: ['jawOpen'], weights: [1] },
});
export const EXPRESSION_IDS = Object.freeze(Object.keys(EXPRESSIONS).filter(id=>!SUPPLEMENTAL_IDS.includes(id)));
export const LABELS = Object.freeze(['neutral', ...EXPRESSION_IDS]);
export const FEATURES = Object.freeze([...new Set(Object.values(EXPRESSIONS).flatMap(e => e.features)), 'eyeWideLeft', 'eyeWideRight', 'eyeBlinkLeft', 'eyeBlinkRight']);
// Order used by guided calibration trials (blink first so squint can use blinks as negatives).
export const GUIDED_EXPRESSIONS = Object.freeze(['blink', 'squint', 'smile', 'raised_eyebrows', 'brow_furrow', 'mouth_opening']);
export const DEFAULT_CONFIG = Object.freeze({
  fixedThresholds: Object.freeze({ brow_furrow: 0.15, smile: 0.25, raised_eyebrows: 0.20, squint: 0.20, mouth_opening: 0.25 }),
  // Indeterminate band half-width = min(uncertaintyMargin, uncertaintyMarginFraction x threshold); see uncertaintyMarginFor.
  uncertaintyMargin: 0.01,
  uncertaintyMarginFraction: 0.1,
  eyeWideThreshold: 0.25,
  calibration: Object.freeze({ durationMs: 5000, minSamples: 30, minCoverage: 0.8, sigmaMultiplier: 3, stdFloor: 0.01, minThreshold: 0.03, maxThreshold: 0.95, maxStd: 0.10, maxMean: 0.45 }),
  temporal: Object.freeze({ persistenceFrames: 3, cooldownMs: 0, maxGapMs: 500, minDurationMs: Object.freeze({ squint: 500 }) }),
  // Initial heuristics, not validated biological cutoffs. Signal = mean(eyeBlinkLeft, eyeBlinkRight).
  blink: Object.freeze({ onsetThreshold: 0.45, offsetThreshold: 0.30, minDurationMs: 100, maxDurationMs: 400, guardMs: 150, maxGapMs: 200, bilateralRatio: 0.5 }),
  guided: Object.freeze({ neutralMs: 10000, trials: 3, holdMs: 2000, blinkWindowMs: 3000, readyMs: 1000, restMs: 2500, countdownMs: 3000,
    onsetGraceMs: 400, transitionMs: 600, minTrials: 2, minPositiveFrames: 20, minNegativeFrames: 60, minF1: 0.6, thresholdStep: 0.01, maxThreshold: 0.95 }),
  experiment: Object.freeze({ countdownMs: 3000, segmentMs: 5000, transitionMs: 600, maxFrames: 30000 }),
});
// Expression-specific margin. A fixed 0.01 margin made 0 <= score <= 0.02 indeterminate for a 0.01 threshold, so
// a negative detection was impossible. The margin now scales with the personalized threshold (never exceeds 0.01).
export function uncertaintyMarginFor(threshold, config = DEFAULT_CONFIG) {
  const cap = config.uncertaintyMargin ?? DEFAULT_CONFIG.uncertaintyMargin, fraction = config.uncertaintyMarginFraction ?? DEFAULT_CONFIG.uncertaintyMarginFraction;
  return Number.isFinite(threshold) ? Math.min(cap, fraction * threshold) : cap;
}
export function configure(overrides = {}) {
  return { ...DEFAULT_CONFIG, ...overrides,
    fixedThresholds: { ...DEFAULT_CONFIG.fixedThresholds, ...overrides.fixedThresholds },
    calibration: { ...DEFAULT_CONFIG.calibration, ...overrides.calibration },
    temporal: { ...DEFAULT_CONFIG.temporal, ...overrides.temporal, minDurationMs: { ...DEFAULT_CONFIG.temporal.minDurationMs, ...overrides.temporal?.minDurationMs } },
    blink: { ...DEFAULT_CONFIG.blink, ...overrides.blink },
    guided: { ...DEFAULT_CONFIG.guided, ...overrides.guided },
    experiment: { ...DEFAULT_CONFIG.experiment, ...overrides.experiment } };
}
