// Explicitly synthetic fixture for software tests, NEVER participant evidence.
import { writeFile,mkdir } from 'node:fs/promises';
import { Collection } from '../emotion/collection.mjs';import { SCHEMA } from '../emotion/schema.mjs';
import { calibrateNeutral,detectExpressions } from '../multi-expression/detection.mjs';import { createEventTracker } from '../multi-expression/events.mjs';
const out=process.argv[2]??'training/synthetic-test/dataset.json';
const neutral=Object.fromEntries(SCHEMA.native.map(k=>[k,.02]));const samples=Array.from({length:151},(_,i)=>({timestamp:i*34,blendshapes:{...neutral}}));const p=calibrateNeutral(samples);p.profile_id='SYNTHETIC-profile';p.trial={expressions:Object.fromEntries(SCHEMA.engineered.map(id=>[id,{threshold:.15,status:'complete'}])),quality:{overall:'complete'}};
const bundle={profile:p,version:0,mode:'trial',config:{},recordings:[{kind:'synthetic_calibration',frames:samples}]};const c=new Collection({participant:'SYNTHETIC-NOT-A-PERSON',breaks:false,id:'SYNTHETIC-emotion-dataset'});c.data.synthetic=true;c.start(0,bundle);
for(let index=0;index<300;index++){
 const tracker=createEventTracker({},`fixture-${index}`),events=[];const label=c.current.label,start=index*5000;
 for(let ms=0;ms<5000;ms+=50){const raw={...neutral},amp=ms<1000?0:ms<2000?(ms-1000)/1000:ms<4000?1:(5000-ms)/1000;const movement=.15+.015*(index%10);
 const channels=[[],['browDownLeft','browDownRight'],['mouthSmileLeft','mouthSmileRight','cheekSquintLeft','cheekSquintRight'],['browInnerUp','browOuterUpLeft','browOuterUpRight','jawOpen'],['browDownLeft','browDownRight','mouthPressLeft','mouthPressRight']][label];for(const k of channels)raw[k]+=(movement+.002*Math.sin(ms/100))*amp;
 const detection=detectExpressions(raw,p,{mode:'trial'});events.push(...tracker.update(detection,start+ms));
 c.frame({timestamp:start+ms,raw,expressions:detection.expressions,valid:true,smoothed_scores:null,smoothing:'none_in_multi_expression_pipeline',blink:{active:false,suppressed:false},states:{},suppression:{},events});}
 c.tick(start+5000);
}
// Resolve only the explicitly supplied output, never a destructive operation.
const {dirname}=await import('node:path');await mkdir(dirname(out),{recursive:true});await writeFile(out,JSON.stringify(c.export(1500000)));
console.log(`SYNTHETIC software fixture written: ${out}`);
