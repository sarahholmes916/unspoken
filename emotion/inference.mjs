import { SCHEMA } from './schema.mjs';
import { SUPPLEMENTAL_IDS, EXPRESSIONS } from '../multi-expression/config.mjs';
import { scoreExpression } from '../multi-expression/detection.mjs';
export const REPRESENTATIONS=['engineered','native','combined'];
// Engineered channels: the original five (legacy 30-feature models) or all eight (48-feature models, training order).
export const ENGINEERED_8=[...SCHEMA.engineered,...SUPPLEMENTAL_IDS];
const engineeredFor=dim=>dim===30?SCHEMA.engineered:ENGINEERED_8;
const channelsOf=(rep,engineered=ENGINEERED_8)=>rep==='engineered'?engineered:SCHEMA.native;
export const featureNames=(rep,engineered=SCHEMA.engineered)=>rep==='combined'?[...featureNames('engineered',ENGINEERED_8).map(n=>'engineered:'+n),...featureNames('native').map(n=>'native:'+n)]:channelsOf(rep,engineered).flatMap(k=>SCHEMA.statistics.map(s=>`${k}:${s}`));
export const featureDimension=(rep,engineered=SCHEMA.engineered)=>featureNames(rep,engineered).length;
// Live neutral statistics for the supplemental scores come from the live calibration of their native channels:
// the mean of a weighted average is exact; the std is the perfect-correlation upper bound sum(w*std). Because
// features use max(std, std_floor) for the duration criterion, this only matters if a bound exceeds the 0.01 floor.
export function withSupplementalNeutral(profile){
 const native=profile?.native_features,expressions={...profile?.expressions};
 for(const id of SUPPLEMENTAL_IDS){const {features,weights}=EXPRESSIONS[id],stats=features.map(k=>native?.[k]);if(stats.some(x=>!Number.isFinite(x?.mean)||!Number.isFinite(x?.std)))continue;expressions[id]={mean:stats.reduce((a,x,i)=>a+weights[i]*x.mean,0),std:stats.reduce((a,x,i)=>a+weights[i]*x.std,0),source:'live_native_calibration_derived'};}
 return {...profile,expressions};
}
export function extractFeatures(frames,calibration,representation,stable=[2000,4000],engineered=SCHEMA.engineered){
 if(representation==='combined')return [...extractFeatures(frames,calibration,'engineered',stable,ENGINEERED_8),...extractFeatures(frames,calibration,'native',stable)];
 const cfg=SCHEMA.features,key=representation==='engineered'?'expression_scores':'blendshapes',stats=calibration.profile[representation==='engineered'?'expressions':'native_features'],out=[];
 for(const name of channelsOf(representation,engineered)){
  const rows=frames.filter(f=>f.tracking_valid&&Number.isFinite(f[key]?.[name])).map(f=>[f.elapsed_ms,f[key][name]]),hold=rows.filter(([t])=>t>=stable[0]&&t<stable[1]);
  if(hold.length<cfg.min_stable_frames||hold.at(-1)[0]-hold[0][0]<cfg.min_stable_coverage_ms)throw Error('Insufficient stable facial movement history');
  const mu=stats?.[name]?.mean,sd=stats?.[name]?.std;if(!Number.isFinite(mu)||!Number.isFinite(sd))throw Error('Missing personalized neutral statistics');
  const values=hold.map(x=>x[1]),mean=values.reduce((a,b)=>a+b,0)/values.length,std=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length),criterion=mu+cfg.sigma_multiplier*Math.max(sd,cfg.std_floor);
  let duration=0,velocity=0,window=[],previous=null,previousSmooth=null;
  for(const [t,v] of rows){if(previous&&t-previous[0]>cfg.max_gap_ms){window=[];previousSmooth=null;}window=window.filter(([a])=>t-a<=cfg.smooth_window_ms);window.push([t,v]);const smooth=window.reduce((a,b)=>a+b[1],0)/window.length;
   if(previous&&t>previous[0]&&t-previous[0]<=cfg.max_gap_ms){const dt=(t-previous[0])/1000;if(previous[1]>criterion)duration+=dt;if(previousSmooth!==null&&t<stable[1])velocity=Math.max(velocity,(smooth-previousSmooth)/dt);}previous=[t,v];previousSmooth=smooth;}
  out.push(mean,Math.max(...values),std,mean-mu,duration,velocity);
 }return out;
}
export function validateModel(m){
 if(m?.format!=='unspoken.emotion_model'||m.schema_version!==1||!REPRESENTATIONS.includes(m.representation)||JSON.stringify(m.classes)!==JSON.stringify(SCHEMA.classes)||JSON.stringify(m.feature_config)!==JSON.stringify(SCHEMA.features))throw Error('Incompatible model schema');
 const engineered=engineeredFor(m.architecture?.[0]),dim=featureDimension(m.representation,engineered);if(JSON.stringify(m.architecture)!==JSON.stringify([dim,16,8,5])||JSON.stringify(m.normalization?.feature_names)!==JSON.stringify(featureNames(m.representation,engineered)))throw Error('Model feature ordering mismatch');
 if(m.normalization.mean.length!==dim||m.normalization.scale.length!==dim||m.normalization.mean.some(x=>!Number.isFinite(x))||m.normalization.scale.some(x=>!Number.isFinite(x)||x<=0))throw Error('Invalid normalization');
 if(m.layers?.length!==3)throw Error('Invalid model layers');
 m.layers.forEach((layer,i)=>{if(layer.activation!==(i<2?'relu':'linear')||layer.weights.length!==m.architecture[i+1]||layer.biases.length!==m.architecture[i+1]||layer.weights.some(row=>row.length!==m.architecture[i]||row.some(x=>!Number.isFinite(x)))||layer.biases.some(x=>!Number.isFinite(x)))throw Error('Invalid model dimensions or weights');});
 if(!Number.isFinite(m.policy?.threshold)||m.policy.threshold<0||m.policy.threshold>1||!Number.isFinite(m.policy?.margin)||m.policy.margin<0||m.policy.margin>1)throw Error('Invalid abstention policy');return m;
}
export function predict(model,features){if(features.length!==model.architecture[0]||features.some(x=>!Number.isFinite(x)))throw Error('Invalid input features');let x=features.map((v,i)=>(v-model.normalization.mean[i])/model.normalization.scale[i]);
 for(const layer of model.layers)x=layer.weights.map((row,j)=>{const value=row.reduce((a,w,i)=>a+w*x[i],layer.biases[j]);return layer.activation==='relu'?Math.max(0,value):value;});
 const max=Math.max(...x),exp=x.map(v=>Math.exp(v-max)),sum=exp.reduce((a,b)=>a+b,0),probabilities=exp.map(v=>v/sum),ordered=[...probabilities].sort((a,b)=>b-a),index=probabilities.indexOf(ordered[0]);const ambiguous=ordered[0]<model.policy.threshold||ordered[0]-ordered[1]<model.policy.margin;
 return {provider:'mediapipe_temporal_nn',model_id:model.model_id,representation:model.representation,probabilities,confidence:ordered[0],emotion:model.classes[index],abstained:ambiguous||index===0,reason:ambiguous?'low_confidence_or_ambiguity':index===0?'neutral':null,calibrated_probabilities:false};
}
// Provider boundary is intentionally independent of detector/calibration. Future image-based providers need their own inputs and label contract.
export function inferEvent(model,event,history,profile,clock=()=>performance.now()){const started=clock(),onset=event.detection_start_time,now=history.at(-1)?.timestamp;if(!profile||!Number.isFinite(onset)||!now||now-onset<1700)return {abstained:true,pending:true,reason:'collecting_temporal_evidence'};
 const end=Math.min(now,onset+2000),needsSupplement=model.architecture[0]!==30&&model.representation!=='native',
  frames=history.filter(f=>f.timestamp>=onset-1000&&f.timestamp<end&&f.profile_id===profile.profile_id&&f.version===event.calibration_version).map(f=>({elapsed_ms:f.timestamp-onset+1000,tracking_valid:f.valid,blendshapes:f.raw,expression_scores:{...Object.fromEntries(SCHEMA.engineered.map(k=>[k,f.expressions[k]?.score])),...(needsSupplement?Object.fromEntries(SUPPLEMENTAL_IDS.map(id=>[id,f.raw?scoreExpression(f.raw,id)??undefined:undefined])):{})}}));
 try{const features=extractFeatures(frames,{profile:needsSupplement?withSupplementalNeutral(profile):profile},model.representation,[1000,end-onset+1000],engineeredFor(model.architecture[0])),extracted=clock();const result=predict(model,features),finished=clock();return {...result,feature_extraction_ms:extracted-started,nn_compute_ms:finished-extracted,latency_ms:finished-started,feature_window:{onset_ms:onset,available_end_ms:end,method:'causal_event_relative'}};}catch(error){return {abstained:true,reason:error.message,latency_ms:clock()-started};}
}
