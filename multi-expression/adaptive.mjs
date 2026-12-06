import { EXPRESSION_IDS, configure } from './config.mjs';
import { detectExpressions, scoreExpression } from './detection.mjs';
import { createEventTracker } from './events.mjs';
export const EMOTIONS = {
  Confused: { expressions: ['brow_furrow', 'squint'], question: 'Are you feeling confused?', instruction: 'Explain more simply with an intuitive example.' },
  Pleased: { expressions: ['smile'], question: 'Are you pleased with this response?', instruction: 'Continue with the same level of detail and approach.' },
  Surprised: { expressions: ['raised_eyebrows', 'mouth_opening'], question: 'Are you surprised?', instruction: 'Clarify the unexpected point and explain why it is true.' },
  Frustrated: { expressions: ['brow_furrow', 'squint'], question: 'Are you feeling frustrated?', instruction: 'Try a different explanation and break it into small steps.' },
  Uncertain: { expressions: ['squint', 'brow_furrow'], question: 'Are you having difficulty understanding this?', instruction: 'Clarify assumptions and explain with an example.' },
  Interested: { expressions: ['raised_eyebrows', 'smile'], question: 'Are you interested in learning more?', instruction: 'Expand with a useful example and additional detail.' },
};
export const ADAPTIVE_DEFAULTS = { historyMs: 10000, maxFrames: 1200, windowMs: 300000, errorCount: 3, minEvents: 3, cooldownMs: 60000, maxChange: .2, wFP: 1, wFN: 1, lambda: 1 };
export class ScoreHistory {
  constructor(options = {}) { this.options = { ...ADAPTIVE_DEFAULTS, ...options }; this.frames = []; }
  prune(now) { this.frames = this.frames.filter(f => f.timestamp >= now - this.options.historyMs).slice(-this.options.maxFrames); }
  push(frame) { if (this.frames.at(-1)?.timestamp >= frame.timestamp) return; this.frames.push(structuredClone(frame)); this.prune(frame.timestamp); }
  snapshot(now) { this.prune(now); return structuredClone(this.frames); }
}
export function localize(frames, emotion, mappings = EMOTIONS) {
  const candidates = [], now = frames.at(-1)?.timestamp ?? 0;
  for (const [relevance, id] of (mappings[emotion]?.expressions ?? []).entries()) {
    let segment = [];
    const finish = () => {
      if (segment.length >= 3 && segment.at(-1).timestamp - segment[0].timestamp >= 200) {
        const scores = segment.map(f => f.expressions[id].score), peak = Math.max(...scores), baseline = segment[0].expressions[id].baseline;
        const onset = segment[0].timestamp, offset = segment.at(-1).timestamp, threshold = segment[0].expressions[id].threshold;
        const competing = segment.filter(f => EXPRESSION_IDS.some(other => other !== id && (f.expressions[other]?.score ?? 0) - (f.expressions[other]?.baseline ?? 0) > peak - baseline)).length / segment.length;
        const surrounding=frames.filter(f=>f.timestamp>=onset-500&&f.timestamp<=offset+500&&(f.timestamp<onset||f.timestamp>offset)&&f.valid).map(f=>f.expressions[id]?.score).filter(Number.isFinite);
        const prominence = Math.max(0,peak-(surrounding.length?Math.min(...surrounding):baseline));
        candidates.push({ expression: id, onset, offset, peak_at: segment[scores.indexOf(peak)].timestamp, peak_score: peak,
          sustained_score: [...scores].sort((a,b)=>a-b)[Math.floor(scores.length/2)], baseline, threshold,
          recognized: segment.some(f => f.states[id]?.active_event), suppressed: segment.some(f => ['cooldown'].includes(f.states[id]?.status)) && !segment.some(f=>f.states[id]?.active_event),
          quality: 'heuristic_candidate', localization: 'automatic', rank: prominence * Math.min(1,(offset-onset)/500) * Math.exp(-(now-offset)/10000) / (1 + relevance * .2 + competing), frames: structuredClone(segment) });
      }
      segment = [];
    };
    for (const f of frames) {
      const x = f.expressions[id];
      if (!f.valid || f.suppression?.calibration || f.suppression?.guided || f.suppression?.emotion_collection || f.suppression?.evaluation || !Number.isFinite(x?.baseline) || !Number.isFinite(x?.score) || (id === 'squint' && f.blink.suppressed) || x.score - x.baseline < .02) { finish(); continue; }
      if (segment.length && (f.timestamp - segment.at(-1).timestamp > 500 || f.profile_id !== segment.at(-1).profile_id || f.version !== segment.at(-1).version)) finish();
      segment.push(f);
    }
    finish();
  }
  return candidates.sort((a,b)=>b.rank-a.rank);
}
export function segmentDetected(sample, id, threshold, config = {}) {
  const cfg = configure(config), tracker = createEventTracker(cfg, 'replay');
  for (const f of sample.frames) {
    const detection = detectExpressions(f.valid ? f.raw : null, null, { ...cfg, fixedThresholds: { ...cfg.fixedThresholds, [id]: threshold } });
    if (tracker.update(detection, f.timestamp, { blink_suppressed: f.blink?.suppressed }).some(e=>e.expression===id)) return true;
  }
  return false;
}
export function optimize(samples, id, current, options = {}, config = {}) {
  const o = { ...ADAPTIVE_DEFAULTS, ...options }, usable = samples.filter(s=>s.expression===id && s.frames.length && !s.synthetic && s.weight > 0);
  const unique=new Map();for(const s of usable){const old=unique.get(s.event_id);if(!old||s.weight>=old.weight)unique.set(s.event_id,s);}usable.splice(0,usable.length,...unique.values());
  const feedback = usable.filter(s=>s.source !== 'original');
  if (!feedback.some(s=>s.weight>=.5 && (s.error===undefined || ['expression_false_positive','expression_false_negative'].includes(s.error))) || !Number.isFinite(current) || new Set(feedback.map(s=>s.event_id)).size < o.minEvents || !usable.some(s=>s.positive) || !usable.some(s=>!s.positive)) return null;
  const loss = t => {
    let fp=0, fn=0, positives=0, negatives=0;
    for (const s of usable) { const predicted = segmentDetected(s,id,t,config); if(s.positive){ positives+=s.weight; if(!predicted)fn+=s.weight; }else{ negatives+=s.weight; if(predicted)fp+=s.weight; } }
    return o.wFP*fp/negatives + o.wFN*fn/positives + o.lambda*(t-current)**2;
  };
  const radius = Math.max(current, .01)*o.maxChange, lo=Math.max(0,current-radius), hi=Math.min(.95,current+radius);
  const before=loss(current); let best={ threshold: current, loss: before };
  for(let k=0;k<=40;k++){ const t=lo+(hi-lo)*k/40, value=loss(t); if(value<best.loss-1e-9)best={threshold:t,loss:value}; }
  return best.loss < before-1e-9 ? { expression:id, previous:current, proposed:best.threshold, before, after:best.loss, examples:feedback.length, effect:best.threshold>current?'Less sensitive':'More sensitive' } : null;
}
export class AdaptiveCalibration {
  constructor(options={}) { this.options={...ADAPTIVE_DEFAULTS,...options}; this.history=new ScoreHistory(this.options); this.mappings=structuredClone(EMOTIONS); this.feedback=[]; this.samples=[]; this.audit=[]; this.versions=[]; this.lastOffer=-Infinity; this.profile=null; this.version=0; this.sequence=0; this.archives=[];this.original=Object.fromEntries(EXPRESSION_IDS.map(id=>[id,null]));this.thresholds={...this.original};this.proposals=[]; }
  attach(profile, originals=[]) {
    if(this.profile?.profile_id===profile?.profile_id)return;
    if(this.profile)this.archives.push({profile_id:this.profile.profile_id,version:this.version,original:this.original,thresholds:this.thresholds,versions:this.versions,samples:this.samples});
    this.profile=structuredClone(profile); this.version=0; this.versions=[]; this.proposals=[]; this.samples=[];
    this.original=Object.fromEntries(EXPRESSION_IDS.map(id=>[id,profile?.trial?.expressions[id]?.threshold ?? (profile?.expressions[id]?.valid ? profile.expressions[id].threshold : null)]));
    this.thresholds={...this.original}; this.samples.push(...originals); this.history.frames=[];
    const saved=[...this.archives].reverse().find(p=>p.profile_id===profile?.profile_id);if(saved){this.version=saved.version;this.thresholds={...saved.thresholds};this.original={...saved.original};this.versions=structuredClone(saved.versions);this.samples=structuredClone(saved.samples);}
  }
  record(data, now=Date.now()) {
    const item={id:`feedback-${++this.sequence}`,timestamp:now,profile_id:this.profile?.profile_id??null,version:this.version,...structuredClone(data)};
    this.feedback.push(item); return item;
  }
  manual(emotion, now=Date.now()) {
    const history=this.history.snapshot(now), candidates=localize(history,emotion,this.mappings), selected=candidates[0]??null;
    const duplicate=selected && this.feedback.some(f=>f.emotion===emotion && f.confirmed && f.segment && f.segment.expression===selected.expression && f.segment.onset<=selected.offset && f.segment.offset>=selected.onset);
    const item=this.record({label_source:'natural_user_self_report',label_reliability:'self_report_not_expression_ground_truth',kind:'manual',emotion,confirmed:true,history,candidates,segment:selected,duplicate:Boolean(duplicate),error:duplicate?null:selected?.recognized?'safeguard_suppressed':selected?'expression_false_negative':'missed_emotional_feedback'},now);
    if(selected?.suppressed)item.error='safeguard_suppressed';
    if(selected && !duplicate && !selected.recognized && !selected.suppressed)this.example(item,true,.5);
    return item;
  }
  example(item,positive,weight) {
    if(!item.segment || item.synthetic || item.segment.frames.some(f=>f.profile_id!==this.profile?.profile_id||f.suppression?.emotion_collection || f.suppression?.evaluation||f.suppression?.guided||f.suppression?.calibration))return;
    this.proposals=[]; this.samples=this.samples.filter(s=>s.feedback_id!==item.id);
    const overlap=this.samples.find(s=>s.expression===item.segment.expression && s.frames[0]?.timestamp<=item.segment.offset && s.frames.at(-1)?.timestamp>=item.segment.onset && s.source==='feedback');
    this.samples.push({feedback_id:item.id,event_id:overlap?.event_id??item.id,expression:item.segment.expression,positive,weight,frames:structuredClone(item.segment.frames),error:item.error,source:'feedback',synthetic:Boolean(item.synthetic)});
  }
  confirm(event, emotion, yes, now=Date.now(), preserved=null) {
    const frames=(preserved??this.history.snapshot(now)).filter(f=>f.timestamp>=event.detection_start_time && f.timestamp<=(event.timestamp+event.duration_ms) && f.profile_id===(event.profile_id??this.profile?.profile_id??null));
    const item=this.record({label_source:'natural_user_confirmation',label_reliability:yes?'confirmed_self_report':'rejected_prediction_no_alternative_label',kind:'confirmation',history:preserved??frames,event,emotion,confirmed:yes,synthetic:event.source==='simulation',error:yes?null:'emotion_inference_error',segment:frames.length?{expression:event.expression,onset:frames[0].timestamp,offset:frames.at(-1).timestamp,frames}:null},now);
    this.example(item,yes,yes?.5:.1); return item;
  }
  correct(item,kind,expression,start,end) {
    this.proposals=[]; this.samples=this.samples.filter(s=>s.feedback_id!==item.id);
    const previousSegment=item.segment?structuredClone(item.segment):null;
    item.corrections??=[];
    item.correction={kind,expression,start,end,timestamp:Date.now()};item.corrections.push(structuredClone(item.correction));
    if(['no_expression','discard','emotion_only'].includes(kind)){item.error=kind==='emotion_only'?'emotion_inference_error':kind==='no_expression'?'missed_emotional_feedback':null;item.segment=null;return;}
    const all=item.history ?? item.candidates?.flatMap(c=>c.frames) ?? item.segment?.frames ?? [];
    const frames=[...new Map(all.filter(f=>f.timestamp>=start&&f.timestamp<=end&&f.valid&&!f.suppression?.emotion_collection&&!f.suppression?.evaluation&&!f.suppression?.guided&&!f.suppression?.calibration).map(f=>[f.timestamp,f])).values()].sort((a,b)=>a.timestamp-b.timestamp);
    if(!frames.length)return;
    item.segment={expression,onset:start,offset:end,frames,localization:'manual_confirmed',peak_at:frames.reduce((a,b)=>(b.expressions[expression]?.score??0)>(a.expressions[expression]?.score??0)?b:a).timestamp};
    const scores=frames.map(f=>f.expressions[expression]?.score).filter(Number.isFinite);Object.assign(item.segment,{peak_score:Math.max(...scores),sustained_score:[...scores].sort((a,b)=>a-b)[Math.floor(scores.length/2)],baseline:frames[0].expressions[expression]?.baseline,threshold:frames[0].expressions[expression]?.threshold,recognized:frames.some(f=>f.states?.[expression]?.active_event),quality:'user_confirmed'});
    item.error=kind==='false_positive'?'expression_false_positive':'expression_false_negative'; this.example(item,kind!=='false_positive',1);
    if(kind==='misclassified'&&previousSegment&&previousSegment.expression!==expression){const positive=item.segment;item.segment=previousSegment;this.example({...item,id:item.id+'-wrong-expression',error:'expression_false_positive'},false,1);item.segment=positive;}
  }
  errors(now=Date.now()){return this.feedback.filter(f=>!f.synthetic&&!f.duplicate&&f.error&&f.timestamp>=now-this.options.windowMs);}
  shouldOffer(now=Date.now()){return this.errors(now).length>=this.options.errorCount && now-this.lastOffer>=this.options.cooldownMs;}
  propose(config={},now=Date.now()) {
    this.lastOffer=now; this.proposals=EXPRESSION_IDS.map(id=>optimize(this.samples,id,this.thresholds[id],this.options,config)).filter(Boolean);
    this.audit.push({type:'recommendation',timestamp:now,version:this.version,errors:this.errors(now).length,proposals:structuredClone(this.proposals)});return this.proposals;
  }
  commit(type='apply',now=Date.now()) {
    if(!this.profile)return false;
    let next;
    if(type==='apply'){if(!this.proposals?.length)return false;next={...this.thresholds};for(const p of this.proposals)next[p.expression]=p.proposed;}
    else if(type==='reset')next={...this.original};
    else if(type==='revert'){if(!this.versions.length)return false;next={...this.versions.at(-1).previous};}
    else return false;
    const change={type,timestamp:now,version:++this.version,previous:{...this.thresholds},thresholds:next,sample_ids:this.samples.map(s=>s.event_id)};
    this.versions.push(change);this.audit.push(change);this.thresholds=next;this.proposals=[];return true;
  }
  exportData(){return structuredClone({schema_version:1,archives:this.archives,options:this.options,mappings:this.mappings,profile_id:this.profile?.profile_id,version:this.version,thresholds:this.thresholds,original:this.original,feedback:this.feedback,samples:this.samples,versions:this.versions,audit:this.audit,objective_note:'Optimization losses are training results, not independent evaluation.'});}
}
