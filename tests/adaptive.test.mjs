import test from 'node:test';
import assert from 'node:assert/strict';
import { ScoreHistory, localize, AdaptiveCalibration, optimize } from '../multi-expression/adaptive.mjs';
import { FEATURES, EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { detectExpressions } from '../multi-expression/detection.mjs';
import { toCSV } from '../multi-expression/experiments.mjs';
const profile={profile_id:'p',expressions:Object.fromEntries(EXPRESSION_IDS.map(id=>[id,{valid:true,mean:.02,threshold:.2}]))};
function frames(score=.18,start=1000,id='brow_furrow') { return Array.from({length:8},(_,i)=>{
 const raw=Object.fromEntries(FEATURES.map(k=>[k,.02]));if(id==='squint'){raw.eyeSquintLeft=score;raw.eyeSquintRight=score;}else{raw.browDownLeft=score;raw.browDownRight=score;}
 return {timestamp:start+i*100,raw,valid:true,expressions:detectExpressions(raw,profile,{mode:'personalized'}).expressions,blink:{suppressed:false},profile_id:'p',version:0,states:{}};
});}
const sample=(positive,score,id)=>({event_id:id,expression:'brow_furrow',positive,weight:1,source:'feedback',frames:frames(score)});
test('buffer expires by time, snapshots copy and maximum frame bound applies',()=>{const b=new ScoreHistory({maxFrames:3});for(const f of frames())b.push(f);assert.equal(b.frames.length,3);const copy=b.snapshot(1700);copy[0].valid=false;assert.equal(b.frames[0].valid,true);assert.equal(b.snapshot(12000).length,0);});
test('localizes below threshold with multiple candidate segments ordered by relevance and recency',()=>{const found=localize([...frames(.12,1000),...frames(.18,3000)],'Confused');assert.equal(found.length,2);assert.equal(found[0].onset,3000);assert.ok(found[0].peak_score<found[0].threshold);assert.equal(found[0].recognized,false);});
test('invalid tracking, blink intervals and invisible emotions do not make training examples',()=>{assert.equal(localize(frames().map(f=>({...f,valid:false})),'Confused').length,0);assert.equal(localize(frames(.2,1000,'squint').map(f=>({...f,blink:{suppressed:true}})),'Uncertain').length,0);assert.equal(localize(frames(.02),'Confused').length,0);const a=new AdaptiveCalibration();a.attach(profile);for(const f of frames(.02))a.history.push(f);const item=a.manual('Confused',1800);assert.equal(item.segment,null);assert.equal(a.samples.length,0);});
test('manual feedback preserves the segment and deduplicates previously confirmed feedback',()=>{const a=new AdaptiveCalibration();a.attach(profile);frames().forEach(f=>a.history.push(f));const first=a.manual('Confused',1800);assert.equal(a.samples.length,1);assert.equal(first.error,'expression_false_negative');assert.equal(a.manual('Confused',1900).duplicate,true);assert.equal(a.samples.length,1);a.history.snapshot(20000);assert.ok(first.segment.frames.length);});
test('safeguard suppression is not a threshold false negative',()=>{const a=new AdaptiveCalibration();a.attach(profile);frames().map(f=>({...f,states:{brow_furrow:{status:'cooldown'}}})).forEach(f=>a.history.push(f));assert.equal(a.manual('Confused',1800).error,'safeguard_suppressed');assert.equal(a.samples.length,0);});
test('false positives raise thresholds and false negatives lower thresholds within bounds',()=>{
 const negative=[sample(false,.22,'1'),sample(false,.22,'2'),sample(false,.22,'3'),{...sample(true,.5,'base'),source:'original'}];
 const up=optimize(negative,'brow_furrow',.2);assert.ok(up.proposed>.2);assert.ok(up.proposed<=.24);
 const positive=[sample(true,.18,'1'),sample(true,.18,'2'),sample(true,.18,'3'),{...sample(false,.02,'base'),source:'original'}];
 const down=optimize(positive,'brow_furrow',.2);assert.ok(down.proposed<.2);assert.ok(down.proposed>=.16);assert.equal(optimize(positive,'smile',.2),null);
});
test('conflicting feedback jointly evaluated, insufficient evidence and weak emotion-only errors retain threshold',()=>{const both=[sample(true,.18,'1'),sample(false,.18,'2'),sample(true,.18,'3'),sample(false,.18,'4')];assert.equal(optimize(both,'brow_furrow',.2),null);assert.equal(optimize(both.slice(0,2),'brow_furrow',.2),null);assert.equal(optimize(both.map(s=>({...s,weight:.1})),'brow_furrow',.2),null);assert.equal(optimize(both,'brow_furrow',0),null);});
test('rejected emotion inference is weak evidence; explicit emotion-only correction removes expression training label',()=>{const a=new AdaptiveCalibration();a.attach(profile);frames().forEach(f=>a.history.push(f));const item=a.confirm({expression:'brow_furrow',profile_id:'p',detection_start_time:1000,timestamp:1500,duration_ms:700},'Confused',false,1800);assert.equal(item.error,'emotion_inference_error');assert.equal(a.samples[0].weight,.1);a.correct(item,'emotion_only','brow_furrow',1000,1700);assert.equal(a.samples.length,0);});
test('recommendation window, cooldown and synthetic exclusion',()=>{const a=new AdaptiveCalibration();a.attach(profile);for(let i=0;i<3;i++)a.record({error:'emotion_inference_error'},1000+i);assert.equal(a.shouldOffer(2000),true);a.propose({},2000);assert.equal(a.shouldOffer(2001),false);assert.equal(a.shouldOffer(62000),true);assert.equal(a.shouldOffer(400000),false);a.record({error:'expression_false_negative',synthetic:true},400000);assert.equal(a.errors(400001).length,0);});
test('versioned application, rollback, reset and exports preserve original thresholds',()=>{const a=new AdaptiveCalibration();a.attach(profile);a.proposals=[{expression:'brow_furrow',previous:.2,proposed:.18}];assert.equal(a.commit(),true);assert.equal(a.version,1);assert.equal(a.thresholds.smile,.2);assert.equal(profile.expressions.brow_furrow.threshold,.2);a.commit('revert');assert.equal(a.thresholds.brow_furrow,.2);assert.equal(a.version,2);a.commit('reset');assert.equal(a.version,3);assert.equal(JSON.parse(JSON.stringify(a.exportData())).versions.length,3);assert.match(toCSV([{adaptive:a.exportData()}]),/objective_note/);});

test('profiles restore adaptive versions and subsequent evaluation frames never train',()=>{
 const a=new AdaptiveCalibration();a.attach(profile);a.proposals=[{expression:'brow_furrow',proposed:.18}];a.commit();a.attach({...profile,profile_id:'p2'});a.attach(profile);assert.equal(a.thresholds.brow_furrow,.18);assert.equal(a.version,1);
 frames().map(f=>({...f,suppression:{evaluation:true}})).forEach(f=>a.history.push(f));a.manual('Confused',1800);assert.equal(a.samples.length,0);
});
test('CSV retains feedback without any chat turns and JSON is serializable', async()=>{
 const {interactionRows}=await import('../llm/export.mjs');const a=new AdaptiveCalibration();a.attach(profile);a.manual('Pleased',1800);
 const data={schema_version:2,exported_at:2000,turns:[],events:[],adaptive:a.exportData()};const rows=interactionRows(JSON.parse(JSON.stringify(data)));
 assert.ok(rows.some(r=>r.record_type==='feedback'&&r.emotion==='Pleased'));assert.match(toCSV(rows),/missed_emotional_feedback/);
});
test('fresh app can review calibration without a profile',()=>{const a=new AdaptiveCalibration();assert.deepEqual(a.propose(),[]);assert.equal(a.commit('reset'),false);});
