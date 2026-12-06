// Reproducible synthetic feature benchmark; never trains or reads participant datasets.
import {readFile,writeFile} from 'node:fs/promises';
import {SCHEMA} from '../emotion/schema.mjs';
import {inferEvent,ENGINEERED_8} from '../emotion/inference.mjs';
import {streamChat} from '../llm/ollama.mjs';
import {OpenFaceClient} from '../openface/client.mjs';
const profile={profile_id:'synthetic-timing',native_features:Object.fromEntries(SCHEMA.native.map(k=>[k,{mean:.05,std:.01}])),expressions:Object.fromEntries(ENGINEERED_8.map(k=>[k,{mean:.05,std:.01}]))};
const frames=Array.from({length:91},(_,i)=>({timestamp:1000+i*33,profile_id:profile.profile_id,version:1,valid:true,raw:Object.fromEntries(SCHEMA.native.map((k,j)=>[k,i>30&&i<55?.3+(j%5)*.03:.05])),expressions:Object.fromEntries(ENGINEERED_8.map(k=>[k,{score:i>30&&i<55?.4:.05}]))}));
const event={timestamp:2100,detection_start_time:2000,calibration_version:1,ended_at:2850};
const manifest=JSON.parse(await readFile(new URL('../emotion/models/manifest.json',import.meta.url)));
const summarize=xs=>({mean_ms:xs.reduce((a,b)=>a+b,0)/xs.length,p95_ms:[...xs].sort((a,b)=>a-b)[Math.floor(xs.length*.95)]});
const report={measured_at:new Date().toISOString(),source:'Synthetic numeric facial frames; actual local JS feature extraction and trained-model execution. No webcam or human confirmation measurements.',temporal_evidence_minimum_ms:1700,ui_poll_interval_ms:150,classifiers:[]};
for(const entry of manifest.models){const model=JSON.parse(await readFile(new URL('../emotion/models/'+entry.file,import.meta.url)));const rows=[];for(let i=0;i<120;i++){const p=inferEvent(model,event,frames,profile);if(!Number.isFinite(p.nn_compute_ms))throw Error(JSON.stringify(p));if(i>=20)rows.push(p);}report.classifiers.push({id:entry.id,n:rows.length,feature_extraction:summarize(rows.map(p=>p.feature_extraction_ms)),nn_computation:summarize(rows.map(p=>p.nn_compute_ms)),total_compute:summarize(rows.map(p=>p.latency_ms))});}
report.openface_health=await new OpenFaceClient().checkHealth();report.openface_inference_ms=null;
if(process.argv.includes('--ollama')){const start=performance.now();let first=null,answerFirst=null,thinkingChunks=0,answerChunks=0;await streamChat({model:'gpt-oss:20b',thinkingLevel:'high',messages:[{role:'user',content:'Reply with only OK.'}],signal:AbortSignal.timeout(120000),onChunk:c=>{if(c.thinking||c.content)first??=performance.now();if(c.thinking)thinkingChunks++;if(c.content){answerFirst??=performance.now();answerChunks++;}}});const end=performance.now();report.ollama={model:'gpt-oss:20b',thinking_level:'high',prompt:'Reply with only OK.',source:'Actual local Ollama HTTP generation, no facial input',request_to_completion_ms:end-start,request_to_first_token_ms:first-start,request_to_first_answer_ms:answerFirst-start,available_interruption_window_ms:end-first,thinking_chunks:thinkingChunks,answer_chunks:answerChunks};}
await writeFile(new URL('../docs/controller-timing-measurements.json',import.meta.url),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
