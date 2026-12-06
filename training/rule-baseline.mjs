import { readFile } from 'node:fs/promises';
import { InteractionController } from '../llm/controller.mjs';
const data=JSON.parse(await readFile(process.argv[2],'utf8'));
const controller=new InteractionController({stream:async()=>{}});
const classes=['Neutral','Confused','Pleased','Surprised','Frustrated'];
const predictions={},latencies=[];
for(const t of data.trials.filter(t=>t.accepted)){const started=performance.now();
 const e=t.events.filter(e=>e.detection_start_time>=t.start_ms&&e.detection_start_time<t.start_ms+4000&&e.duration_ms>=controller.settings.minMs&&e.tracking_quality==='usable'&&!e.overlaps_blink&&e.confidence?.margin>=controller.settings.minMargin).sort((a,b)=>a.timestamp-b.timestamp)[0];
 predictions[t.trial_id]=e?classes.indexOf(controller.settings.emotionMappings[e.expression]):-1;latencies.push(performance.now()-started);
}
process.stdout.write(JSON.stringify({predictions,inference_latency_ms:latencies.sort((a,b)=>a-b)[Math.floor(latencies.length/2)]??null,note:'Actual recorded expression events and default controller mappings; Uncertain is out of the five-class vocabulary and abstains. No invented Neutral or Frustrated mapping. Chat-specific typing/cooldown policy is not available in posed trials.'}));
