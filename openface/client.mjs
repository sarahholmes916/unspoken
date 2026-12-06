// OpenFace provider client: pure logic (no DOM) so it can be unit-tested. Images live only in memory and only inside FrameBuffer.
export const OPENFACE_URL = 'http://127.0.0.1:8765';
// OpenFace uses the AffectNet-8 vocabulary. Only these map to Unspoken classes; "Confused" has no OpenFace counterpart and the others are non-comparable.
export const LABEL_MAP = Object.freeze({
  Neutral: { to: 'Neutral', kind: 'exact' }, Happy: { to: 'Pleased', kind: 'approximate' }, Surprise: { to: 'Surprised', kind: 'approximate' }, Anger: { to: 'Frustrated', kind: 'approximate' },
});
export function compareLabels(nnEmotion, openfaceEmotion) {
  const m = LABEL_MAP[openfaceEmotion];
  if (!nnEmotion || !openfaceEmotion) return { relation: 'unavailable', mapped: null, mapping: null };
  if (!m) return { relation: 'non-comparable', mapped: null, mapping: `OpenFace "${openfaceEmotion}" has no Unspoken class` };
  return { relation: m.to === nnEmotion ? 'agree' : 'disagree', mapped: m.to, mapping: `${openfaceEmotion} -> ${m.to} (${m.kind} mapping)` };
}
export function summarizeFrames(results) {
  const ok = results.filter(r => r.emotion);
  if (!ok.length) return null;
  const votes = {};
  ok.forEach(r => { votes[r.emotion] = (votes[r.emotion] ?? 0) + 1; });
  const emotion = Object.entries(votes).sort((a, b) => b[1] - a[1] || (b[0] === ok.at(-1).emotion) - (a[0] === ok.at(-1).emotion))[0][0];
  const mean = obj => Object.fromEntries(Object.keys(ok[0][obj]).map(k => [k, ok.reduce((s, r) => s + r[obj][k], 0) / ok.length]));
  return { emotion, votes, frames_used: ok.length, emotion_scores: mean('emotion_scores'), action_units: mean('action_units') };
}
// Short-lived in-memory image ring. Never persisted or exported; frames expire after maxAgeMs and are dropped once used.
export class FrameBuffer {
  constructor({ maxAgeMs = 6000, maxFrames = 12, now = () => Date.now() } = {}) { Object.assign(this, { maxAgeMs, maxFrames, now }); this.frames = []; }
  push(dataUrl, timestamp = this.now()) { this.frames.push({ timestamp, dataUrl }); this.prune(); }
  prune() { const t = this.now(); this.frames = this.frames.filter(f => t - f.timestamp <= this.maxAgeMs).slice(-this.maxFrames); }
  // Up to `count` temporally spaced frames observed at or before `until` (never future frames), starting no earlier than `since`.
  select(since, until = this.now(), count = 3) {
    this.prune(); const pool = this.frames.filter(f => f.timestamp >= since && f.timestamp <= until);
    if (pool.length <= count) return pool;
    return Array.from({ length: count }, (_, i) => pool[Math.round(i * (pool.length - 1) / (count - 1))]);
  }
  consume(frames) { const used = new Set(frames); this.frames = this.frames.filter(f => !used.has(f)); }
  clear() { this.frames = []; }
}
export class OpenFaceClient {
  constructor({ url = OPENFACE_URL, fetchImpl = (...a) => fetch(...a), cooldownMs = 5000, timeoutMs = 10000, now = () => Date.now() } = {}) {
    Object.assign(this, { url, fetchImpl, cooldownMs, timeoutMs, now }); this.busy = false; this.lastStart = -Infinity; this.health = { ready: false, reason: 'not_checked' };
  }
  async checkHealth() {
    try { const r = await this.fetchImpl(this.url + '/health', { signal: AbortSignal.timeout(2000) }); this.health = await r.json(); } catch { this.health = { ready: false, reason: 'service_unreachable' }; }
    return this.health;
  }
  // Resolves to {ok:false, reason} for every failure; never throws, so the MediaPipe pipeline cannot be affected.
  async analyze(frames, { force = false } = {}) {
    if (!frames.length) return { ok: false, reason: 'no_frames' };
    if (this.busy) return { ok: false, reason: 'busy' };
    if (!force && this.now() - this.lastStart < this.cooldownMs) return { ok: false, reason: 'cooldown' };
    this.busy = true; this.lastStart = this.now(); const started = performance.now();
    try {
      const r = await this.fetchImpl(this.url + '/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ frames: frames.map(f => f.dataUrl) }), signal: AbortSignal.timeout(this.timeoutMs) });
      const body = await r.json(); return { ...body, round_trip_ms: performance.now() - started };
    } catch (e) { this.health = { ready: false, reason: 'service_unreachable' }; return { ok: false, reason: 'service_unreachable' }; } finally { this.busy = false; }
  }
}
export const RECORD_FIELDS = ['timestamp', 'event_id', 'turn_id', 'stale_turn', 'trigger', 'camera_angle', 'prompted_emotion', 'event_expression', 'tracking_quality', 'nn_model_id', 'nn_emotion', 'nn_confidence', 'nn_abstained', 'nn_abstain_reason', 'nn_latency_ms',
  'openface_emotion', 'openface_votes', 'openface_frames_used', 'relation', 'mapping', 'openface_latency_ms', 'openface_round_trip_ms', 'device', 'status'];
// Numbers and metadata only. Frames/data URLs are never part of a record.
export function toRows(records) {
  return records.map(r => ({ ...Object.fromEntries(RECORD_FIELDS.map(k => [k, typeof r[k] === 'object' && r[k] !== null ? JSON.stringify(r[k]) : r[k] ?? ''])),
    ...Object.fromEntries(Object.entries(r.action_units ?? {}).map(([k, v]) => ['openface_' + k.split(' ')[0], v])), ...Object.fromEntries(Object.entries(r.emotion_scores ?? {}).map(([k, v]) => ['openface_score_' + k, v])) }));
}
