// Numeric measurements only. Ended events survive long enough for causal temporal inference.
export class EventEvidence {
  constructor(ttlMs = 30000) { this.ttlMs = ttlMs; this.records = new Map(); this.turnId = null; }
  update(events, history, turn, now) {
    if (this.turnId !== turn?.id) { this.records.clear(); this.turnId = turn?.id; }
    if (!turn) return [];
    for (const event of events) {
      if (event.detection_start_time < turn.started_at || now - event.timestamp > this.ttlMs) continue;
      let r = this.records.get(event.id);
      if (!r) { r = { event: {}, frames: [], turn_id: turn.id }; this.records.set(event.id, r); }
      Object.assign(r.event, structuredClone(event), { turn_id: turn.id });
    }
    for (const [id,r] of this.records) {
      if (now - r.event.timestamp > this.ttlMs) { this.records.delete(id); continue; }
      const onset = r.event.detection_start_time;
      const frames = new Map(r.frames.map(f => [f.timestamp,f]));
      for (const f of history) if (f.timestamp >= onset - 1000 && f.timestamp <= onset + 2100) frames.set(f.timestamp, f);
      r.frames = [...frames.values()].sort((a,b) => a.timestamp-b.timestamp).slice(-1200);
    }
    while (this.records.size > 200) this.records.delete(this.records.keys().next().value);
    return [...this.records.values()];
  }
}
