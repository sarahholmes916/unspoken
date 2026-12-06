import { fileURLToPath } from 'node:url';
import { readFile,writeFile } from 'node:fs/promises';import { resolve } from 'node:path';
import { validateDataset } from '../emotion/collection.mjs';import { validateSupplement } from '../emotion/supplemental.mjs';import { SUPPLEMENTAL_IDS,EXPRESSION_IDS,uncertaintyMarginFor } from '../multi-expression/config.mjs';import { scoreExpression,statistics } from '../multi-expression/detection.mjs';import { createEventTracker } from '../multi-expression/events.mjs';
export function enrich(original,profiles){validateDataset(original);const byAngle=Object.fromEntries(profiles.map(p=>{validateSupplement(p);return[p.camera_angle,p];}));if(!byAngle.angle1||!byAngle.angle2)throw Error('Both explicit camera-angle profiles are required');
 const data=structuredClone(original);data.retrospective={schema_version:1,created_at:Date.now(),profiles:structuredClone(byAngle),engineered_channels:[...original.schema.engineered,...SUPPLEMENTAL_IDS],warning:'Retrospective calibration; camera configurations approximately reproduced. Emotion labels unchanged.'};
 const summary={accepted_trials:data.trials.filter(t=>t.accepted).length,per_emotion:{},per_block:{},assignments:{},thresholds:{},detections:Object.fromEntries(SUPPLEMENTAL_IDS.map(id=>[id,0])),baseline_fallbacks:[],missing_frames:0,unprocessed_trials:[],original_profile_ids:[...new Set(data.trials.map(t=>t.profile_id))]};
 for(const [angle,p]of Object.entries(byAngle)){summary.thresholds[angle]=Object.fromEntries(SUPPLEMENTAL_IDS.map(id=>[id,p.expressions[id].threshold]));for(const b of p.block_ids)summary.assignments[b]={angle,profile_id:p.profile_id};}
 for(const t of data.trials){if(t.accepted){summary.per_emotion[t.emotion]=(summary.per_emotion[t.emotion]??0)+1;summary.per_block[t.block]=(summary.per_block[t.block]??0)+1;}
  const angle=t.block<=3?'angle1':'angle2',p=byAngle[angle],base=data.calibrations[t.calibration_key],neutral=base.recordings.flatMap(r=>r.frames??r.session?.frames??[]).filter(f=>f.phase==='neutral'&&f.face_present!==false),baselines={};
  for(const id of SUPPLEMENTAL_IDS){const values=neutral.map(f=>scoreExpression(f.raw_blendshapes??f.blendshapes??{},id)).filter(Number.isFinite);if(values.length>=30){baselines[id]=statistics(values,p.settings.calibration);baselines[id].source='original_trial_calibration_recordings';}else{baselines[id]={...p.expressions[id].neutral,source:'supplemental_neutral_fallback'};summary.baseline_fallbacks.push({trial_id:t.trial_id,expression:id,angle});}}
  const tracker=createEventTracker(p.settings,`retro-${t.trial_id}`),proxy=['brow_furrow','raised_eyebrows','mouth_opening'],events=[];
  t.supplemental={profile_id:p.profile_id,camera_angle:angle,retrospective:true,neutral:baselines,events};
  for(const f of t.frames){const scores=Object.fromEntries(SUPPLEMENTAL_IDS.map(id=>[id,scoreExpression(f.blendshapes,id)])),valid=f.tracking_valid&&Object.values(scores).every(Number.isFinite);if(!valid)summary.missing_frames++;
   const expr=Object.fromEntries(EXPRESSION_IDS.map(id=>[id,{score:0,threshold:1,baseline:0,delta:0,detected:false}]));const states={};SUPPLEMENTAL_IDS.forEach((id,i)=>{const score=scores[id],threshold=p.expressions[id].threshold,detected=!valid||Math.abs(score-threshold)<=uncertaintyMarginFor(threshold,p.settings)+Number.EPSILON?null:score>threshold;states[id]=detected;expr[proxy[i]]={score,threshold,baseline:baselines[id].mean,delta:score-baselines[id].mean,detected};});
   events.push(...tracker.update({expressions:expr,quality:valid?'usable':'uncertain',supporting_features:{},mode:'supplemental'},f.timestamp_ms));
   f.supplemental={raw_scores:scores,smoothed_scores:null,smoothing:'none_in_multi_expression_pipeline',thresholds:summary.thresholds[angle],detected:states,profile_id:p.profile_id,camera_angle:angle,retrospective:true};
  }
  tracker.reset(t.end_ms,'trial_end');for(const e of events){e.expression=SUPPLEMENTAL_IDS[proxy.indexOf(e.expression)];e.retrospective=true;summary.detections[e.expression]++;}
 }
 data.retrospective.verification=summary;return {data,summary};
}
if(process.argv[1]&&resolve(process.argv[1])===resolve(fileURLToPath(import.meta.url))){
 const [source,a,b,out,report]=process.argv.slice(2);if(!report)throw Error('Usage: node training/retrospective.mjs original.json angle1.json angle2.json enriched.json verification.json');if([source,a,b].some(p=>resolve(p)===resolve(out)||resolve(p)===resolve(report))||resolve(out)===resolve(report))throw Error('Output paths must differ from all inputs');
 const inputs=await Promise.all([source,a,b].map(async p=>JSON.parse((await readFile(p,'utf8')).replace(/^\uFEFF/,''))));const {data,summary}=enrich(inputs[0],inputs.slice(1));await writeFile(out,JSON.stringify(data));await writeFile(report,JSON.stringify(summary,null,2));console.log('Enriched dataset saved separately. Review verification summary; no neural training was started.');
}
