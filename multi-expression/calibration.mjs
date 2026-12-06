import { EXPRESSION_IDS, configure } from './config.mjs';
import { calibrateNeutral, scoreExpression, describeDistribution, percentile, validScore } from './detection.mjs';
import { createBlinkTracker } from './blink.mjs';

const clone = value => JSON.parse(JSON.stringify(value));
export const OBJECTIVE = 'maximize_frame_f1; ties resolved by the median tied threshold on a fixed grid';
export const PROFILE_FORMAT = 'unspoken.calibration_profile';

// ---- Data partitioning ------------------------------------------------------------------------------------------
// Positives: labeled hold frames after the reaction-latency grace period.
// Negatives: neutral stage, rest frames after the release transition, and natural-blink trial frames (so squint
// learns that blinking is not squinting). Frames from OTHER expressions' holds are excluded from both classes:
// simultaneous expressions are allowed, so they are not reliable negatives.
// Folds are trial rounds (trial-level), never random frames, because adjacent frames are strongly correlated.
export function partitionFrames(frames, id, g) {
  const positives = [], negatives = [];
  for (const f of frames) {
    if (!f.face_present) continue;
    const score = scoreExpression(f.raw_blendshapes, id);
    if (score === null) continue;
    if (f.phase === 'hold' && f.prompted_label === id) { if (f.segment_elapsed_ms >= g.onsetGraceMs) positives.push({ score, fold: f.fold, trial_id: f.trial_id }); }
    else if (f.phase === 'neutral') negatives.push({ score, fold: Math.min(g.trials, Math.floor(f.segment_elapsed_ms / (g.neutralMs / g.trials)) + 1), trial_id: f.trial_id });
    else if (f.phase === 'rest' && f.segment_elapsed_ms >= g.transitionMs) negatives.push({ score, fold: f.fold, trial_id: f.trial_id });
    else if (f.phase === 'hold' && f.prompted_label === 'blink' && id !== 'blink') negatives.push({ score, fold: f.fold, trial_id: f.trial_id, blink: true });
  }
  return { positives, negatives };
}
export function metricsAt(positives, negatives, threshold) {
  const tp = positives.filter(p => p.score > threshold).length, fn = positives.length - tp;
  const fp = negatives.filter(n => n.score > threshold).length, tn = negatives.length - fp;
  const precision = tp + fp ? tp / (tp + fp) : 0, recall = tp + fn ? tp / (tp + fn) : 0;
  return { threshold, tp, fp, fn, tn, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0, fpr: fp + tn ? fp / (fp + tn) : null };
}
export function pickThreshold(positives, negatives, g) {
  let best = -1, ties = [];
  for (let k = 1; k * g.thresholdStep <= g.maxThreshold + 1e-9; k++) {
    const t = +(k * g.thresholdStep).toFixed(6), { f1 } = metricsAt(positives, negatives, t);
    if (f1 > best + 1e-12) { best = f1; ties = [t]; } else if (Math.abs(f1 - best) <= 1e-12) ties.push(t);
  }
  return metricsAt(positives, negatives, ties[Math.floor((ties.length - 1) / 2)]);
}
export function learnExpressionThreshold(frames, id, neutralStat, config = {}) {
  const g = configure(config).guided, { positives, negatives } = partitionFrames(frames, id, g);
  const positiveTrials = new Set(positives.map(p => p.trial_id)).size;
  const reasons = [];
  if (positiveTrials < g.minTrials) reasons.push('insufficient_positive_trials');
  if (positives.length < g.minPositiveFrames) reasons.push('insufficient_positive_frames');
  if (negatives.length < g.minNegativeFrames) reasons.push('insufficient_negative_frames');
  const posStats = describeDistribution(positives.map(p => p.score)), negStats = describeDistribution(negatives.map(p => p.score));
  const neutralThreshold = neutralStat?.valid ? neutralStat.threshold : null;
  const entry = { id, neutral_threshold: neutralThreshold, positive_stats: posStats, negative_stats: negStats, positive_trials: positiveTrials,
    positive_frames: positives.length, negative_frames: negatives.length, blink_negative_frames: negatives.filter(n => n.blink).length,
    separation: posStats.p50 !== null && negStats.p95 !== null ? posStats.p50 - negStats.p95 : null, objective: OBJECTIVE,
    selection: null, cross_validation: null, learned_candidate: null };
  if (!reasons.length) {
    const best = pickThreshold(positives, negatives, g);
    entry.learned_candidate = best; entry.selection = best;
    // Leave-one-round-out: choose on the other rounds, score on the held-out round. Internal check only; not independent test accuracy.
    const folds = [...new Set(positives.map(p => p.fold))].sort(), byFold = [];
    for (const fold of folds) {
      const train = [positives.filter(p => p.fold !== fold), negatives.filter(n => n.fold !== fold)], test = [positives.filter(p => p.fold === fold), negatives.filter(n => n.fold === fold)];
      if (!train[0].length || !train[1].length || !test[0].length) continue;
      const t = pickThreshold(train[0], train[1], g), m = metricsAt(test[0], test[1], t.threshold);
      byFold.push({ held_out_round: fold, threshold: t.threshold, precision: m.precision, recall: m.recall, f1: m.f1, fpr: m.fpr });
    }
    entry.cross_validation = { method: 'leave_one_round_out', folds: byFold, mean_f1: byFold.length ? byFold.reduce((a, b) => a + b.f1, 0) / byFold.length : null,
      note: 'Internal validation on calibration trials. Not independent test accuracy.' };
    if (best.f1 < g.minF1) reasons.push('poor_separation');
    if (entry.separation !== null && entry.separation <= 0) reasons.push('overlapping_distributions');
  }
  const learned = !reasons.length;
  Object.assign(entry, learned ? { status: 'complete', method: 'trial_f1', threshold: entry.selection.threshold, reasons: [] }
    : neutralThreshold !== null ? { status: 'provisional', method: 'neutral_baseline_fallback', threshold: neutralThreshold, reasons }
    : { status: 'pending', method: null, threshold: null, reasons: [...reasons, 'no_neutral_fallback'] });
  return entry;
}

// ---- Blink calibration ------------------------------------------------------------------------------------------
const blinkSignal = raw => (validScore(raw?.eyeBlinkLeft) && validScore(raw?.eyeBlinkRight)) ? (raw.eyeBlinkLeft + raw.eyeBlinkRight) / 2 : null;
export function calibrateBlink(frames, config = {}) {
  const cfg = configure(config), g = cfg.guided;
  const windows = new Map();
  for (const f of frames) if (f.phase === 'hold' && f.prompted_label === 'blink') {
    const w = windows.get(f.trial_id) ?? { peak: null, start: f.timestamp, end: f.timestamp }; w.end = f.timestamp;
    const s = f.face_present ? blinkSignal(f.raw_blendshapes) : null; if (s !== null && (w.peak === null || s > w.peak)) w.peak = s; windows.set(f.trial_id, w);
  }
  const peaks = [...windows.values()].map(w => w.peak).filter(p => p !== null);
  const reasons = windows.size < g.minTrials ? ['insufficient_blink_trials'] : [];
  const def = { onsetThreshold: cfg.blink.onsetThreshold, offsetThreshold: cfg.blink.offsetThreshold };
  const medianPeak = percentile(peaks, 0.5);
  const onset = medianPeak === null ? def.onsetThreshold : Math.min(def.onsetThreshold, Math.max(0.2, +(0.5 * medianPeak).toFixed(3)));
  const learned = { onsetThreshold: onset, offsetThreshold: +Math.max(0.05, Math.min(0.65 * onset, onset - 0.05)).toFixed(3) };
  const replay = candidate => {
    const tracker = createBlinkTracker({ ...cfg, blink: { ...cfg.blink, ...candidate } }), events = [];
    for (const f of frames) events.push(...tracker.update(f.face_present ? f.raw_blendshapes : null, f.timestamp).events);
    const hit = [...windows.entries()].filter(([, w]) => events.some(e => e.category === 'blink' && e.start_time >= w.start - 200 && e.start_time <= w.end)).length;
    return { ...candidate, trials_with_blink: hit, blink_events_total: events.filter(e => e.category === 'blink').length, durations_ms: (d => ({ count: d.length, median: percentile(d, 0.5), min: d.length ? Math.min(...d) : null, max: d.length ? Math.max(...d) : null }))(events.filter(e => e.category === 'blink').map(e => e.duration_ms)) };
  };
  const candidates = [{ name: 'default', ...replay(def) }];
  if (learned.onsetThreshold !== def.onsetThreshold) candidates.push({ name: 'learned', ...replay(learned) });
  // Prefer the candidate that finds blinks in more blink trials; ties keep the conservative default.
  const chosen = candidates.reduce((a, b) => b.trials_with_blink > a.trials_with_blink ? b : a);
  if (chosen.trials_with_blink < Math.min(g.minTrials, windows.size) || !windows.size) reasons.push('blinks_not_reliably_detected');
  return { status: reasons.length ? 'provisional' : 'complete', reasons, trials: windows.size, trials_with_blink: chosen.trials_with_blink, peak_stats: describeDistribution(peaks),
    selected: chosen.name, config: { onsetThreshold: chosen.onsetThreshold, offsetThreshold: chosen.offsetThreshold }, candidates,
    note: 'Blink duration limits are configurable heuristics, not validated biological cutoffs.' };
}

// ---- Profile -----------------------------------------------------------------------------------------------------
// The profile keeps the neutral-only fields (expressions/features/valid...) at top level so detectExpressions works
// unchanged in 'fixed' and 'personalized' modes, and adds `trial` for the trial-based method.
export function buildTrialProfile({ frames, session = {}, config = {}, modelInfo = null, name = null, parent = null, id = null, now = Date.now(), expressions = null }) {
  const cfg = configure(config), g = cfg.guided;
  const collected = expressions ?? session.expressions ?? [...new Set(frames.filter(f => f.phase === 'hold').map(f => f.prompted_label))];
  const neutralFrames = frames.filter(f => f.phase === 'neutral');
  const base = parent ? clone(parent)
    : calibrateNeutral(neutralFrames.map(f => ({ timestamp: f.timestamp, blendshapes: f.face_present ? f.raw_blendshapes : null })), { ...cfg, calibration: { ...cfg.calibration, durationMs: g.neutralMs } });
  const prior = parent?.trial ?? null, entries = {};
  for (const exprId of EXPRESSION_IDS) {
    entries[exprId] = collected.includes(exprId) ? learnExpressionThreshold(frames, exprId, base.expressions[exprId], cfg)
      : prior?.expressions?.[exprId] ?? { id: exprId, status: 'pending', threshold: null, neutral_threshold: base.expressions[exprId]?.valid ? base.expressions[exprId].threshold : null, reasons: ['not_collected'] };
  }
  const blink = collected.includes('blink') ? calibrateBlink(frames, cfg) : prior?.blink ?? { status: 'pending', reasons: ['not_collected'], config: null };
  const statuses = Object.values(entries).map(e => e.status);
  const total = frames.length, valid = frames.filter(f => f.face_present).length;
  const history = [...(prior?.history ?? []), { session_id: session.id ?? null, at: now, expressions: collected, kind: parent ? 'recalibration' : 'full' }];
  const profile = { ...base, schema_version: 2, profile_id: id ?? `profile-${now}`, name: name ?? `Guided calibration ${new Date(now).toISOString()}`,
    method: 'guided_trials_v1', created_at: base.created_at ?? now, created_at_iso: new Date(now).toISOString(), parent_profile_id: parent?.profile_id ?? null, model: modelInfo,
    neutral_stage: { duration_ms: g.neutralMs, valid_frames: base.sample_count ?? null, statistics_note: 'Per-feature mean, std, median, p5, p50, p95 and valid-frame counts are in `features` and `expressions`.' },
    trial: { objective: OBJECTIVE, validation: 'leave_one_round_out', expressions: entries, blink,
      session_ids: [...new Set([...(prior?.session_ids ?? []), ...(session.id ? [session.id] : [])])], history,
      trial_counts: Object.fromEntries([...EXPRESSION_IDS, 'blink'].map(k => [k, k === 'blink' ? blink.trials ?? 0 : entries[k].positive_trials ?? 0])),
      quality: { neutral_valid: Boolean(base.valid), complete: EXPRESSION_IDS.filter(k => entries[k].status === 'complete'), provisional: EXPRESSION_IDS.filter(k => entries[k].status === 'provisional'),
        pending: EXPRESSION_IDS.filter(k => entries[k].status === 'pending'), blink_status: blink.status, session_valid_frame_fraction: total ? valid / total : null,
        overall: statuses.every(s => s === 'complete') && blink.status === 'complete' ? 'complete' : statuses.every(s => s === 'pending') ? 'incomplete' : 'provisional' },
      note: 'Prompted labels are proxies, not manually verified ground truth. Thresholds are unitless blendshape-score cutoffs.' } };
  return profile;
}
export function profileMode(profile) { return profile?.trial ? 'trial' : 'personalized'; }

// ---- Import / export ---------------------------------------------------------------------------------------------
const finiteOrNull = v => v === null || v === undefined || (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1);
export function validateProfile(p) {
  const errors = [];
  if (!p || typeof p !== 'object' || Array.isArray(p)) return ['profile_not_an_object'];
  if (![1, 2].includes(p.schema_version)) errors.push('unsupported_schema_version');
  if (!p.expressions || typeof p.expressions !== 'object') errors.push('missing_expressions');
  else for (const id of EXPRESSION_IDS) {
    const e = p.expressions[id];
    if (!e || typeof e !== 'object') errors.push(`missing_expression_${id}`);
    else if (!finiteOrNull(e.threshold) || !finiteOrNull(e.mean) || !(e.std === null || e.std === undefined || (Number.isFinite(e.std) && e.std >= 0))) errors.push(`invalid_neutral_stats_${id}`);
  }
  if (p.trial !== undefined) {
    if (!p.trial || typeof p.trial !== 'object' || !p.trial.expressions) errors.push('invalid_trial_section');
    else {
      for (const id of EXPRESSION_IDS) {
        const t = p.trial.expressions[id];
        if (!t || !finiteOrNull(t.threshold) || !['complete', 'provisional', 'pending'].includes(t.status)) errors.push(`invalid_trial_threshold_${id}`);
      }
      const bc = p.trial.blink?.config;
      if (bc && !(bc.onsetThreshold > bc.offsetThreshold && bc.offsetThreshold > 0 && bc.onsetThreshold <= 1)) errors.push('invalid_blink_config');
    }
  }
  return errors;
}
export function exportProfile(profile, now = Date.now()) {
  return JSON.stringify({ format: PROFILE_FORMAT, format_version: 1, exported_at: now, privacy: 'Contains blendshape statistics only; no images or video.', profile }, null, 2);
}
// Never overwrites: a colliding id gets a new suffix. Accepts wrapped exports, v2 profiles, and v1 neutral-only profiles.
export function importProfile(text, { existingIds = [], now = Date.now() } = {}) {
  if (typeof text !== 'string' || text.length > 5_000_000) throw new Error('Profile file is empty or too large');
  let data; try { data = JSON.parse(text); } catch { throw new Error('Profile is not valid JSON'); }
  const profile = data?.format === PROFILE_FORMAT ? data.profile : data;
  const errors = validateProfile(profile);
  if (errors.length) throw new Error(`Invalid calibration profile: ${errors.join(', ')}`);
  const out = clone(profile);
  const base = String(out.profile_id ?? `imported-${now}`).slice(0, 80);
  let id = base, n = 1;
  while (existingIds.includes(id)) id = `${base}-imported-${n++}`;
  out.profile_id = id;
  out.name = String(out.name ?? id).slice(0, 80);
  out.imported = true; out.imported_at = now;
  return out;
}
