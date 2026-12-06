// Live events for frowning, lip pressing and eye widening, using the thresholds from the (auto-accepted) supplemental calibration.
// Uses the same event tracker, persistence and cooldown rules as the five original expressions via proxy slots (as retrospective.mjs does).
import { SUPPLEMENTAL_IDS, EXPRESSION_IDS, uncertaintyMarginFor } from '../multi-expression/config.mjs';
import { scoreExpression } from '../multi-expression/detection.mjs';
import { createEventTracker, confidenceOf } from '../multi-expression/events.mjs';
const PROXY = ['brow_furrow', 'raised_eyebrows', 'mouth_opening'];
export class LiveSupplemental {
  constructor(sessionId = 'live-supp') { this.thresholds = null; this.lastTimestamp = -Infinity; this.tracker = createEventTracker({}, sessionId); this.angle = null; }
  // thresholds: { frowning: {threshold, mean}, ... }; only expressions with a finite threshold are detected.
  setThresholds(thresholds, angle = null) { this.thresholds = thresholds; this.angle = angle; this.tracker.reset(undefined, 'thresholds_changed'); }
  get ready() { return SUPPLEMENTAL_IDS.some(id => Number.isFinite(this.thresholds?.[id]?.threshold)); }
  // frames: live history entries {timestamp, raw, valid, profile_id, version}; only frames newer than the last processed one are used.
  process(frames) {
    const out = [];
    if (!this.ready) return out;
    for (const f of frames) {
      if (!(f.timestamp > this.lastTimestamp)) continue;
      this.lastTimestamp = f.timestamp;
      const expressions = Object.fromEntries(EXPRESSION_IDS.map(id => [id, { score: 0, threshold: 1, baseline: 0, delta: 0, detected: false }]));
      let usable = Boolean(f.valid);
      SUPPLEMENTAL_IDS.forEach((id, i) => {
        const t = this.thresholds[id]?.threshold, score = f.valid && f.raw ? scoreExpression(f.raw, id) : null;
        if (!Number.isFinite(t)) return;
        const detected = score === null || Math.abs(score - t) <= uncertaintyMarginFor(t) + Number.EPSILON ? null : score > t;
        expressions[PROXY[i]] = { score: score ?? 0, threshold: t, baseline: this.thresholds[id].mean ?? 0, delta: (score ?? 0) - (this.thresholds[id].mean ?? 0), detected };
      });
      for (const e of this.tracker.update({ expressions, quality: usable ? 'usable' : 'uncertain', supporting_features: {}, mode: 'supplemental' }, f.timestamp)) {
        const id = SUPPLEMENTAL_IDS[PROXY.indexOf(e.expression)], current = { score: e.score, threshold: e.threshold };
        out.push(Object.assign(e, { expression: id, source: 'supplemental_live', tracking_quality: 'usable', overlaps_blink: false, profile_id: f.profile_id, calibration_version: f.version,
          confidence: confidenceOf(current, { quality: 'usable' }, false), camera_angle: this.angle }));
      }
    }
    return out;
  }
}
