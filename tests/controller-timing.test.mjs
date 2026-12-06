import test from 'node:test';
import assert from 'node:assert/strict';
import { InteractionController } from '../llm/controller.mjs';
import { EventEvidence } from '../llm/evidence.mjs';
import { createEventTracker } from '../multi-expression/events.mjs';
import { EXPRESSION_IDS } from '../multi-expression/config.mjs';
import { inferEvent } from '../emotion/inference.mjs';
import { readFileSync } from 'node:fs';
const flush=()=>new Promise(r=>setImmediate(r));
function setup(){let now=1000;const requests=[];const c=new InteractionController({now:()=>now,stream:r=>new Promise(resolve=>{requests.push({...r,finish:resolve});r.signal.addEventListener('abort',resolve);})});c.settings.mode='mid';return {c,requests,time:n=>now=n};}
const event=(extra={})=>({id:'e',timestamp:1600,detection_start_time:1100,duration_ms:600,expression:'brow_furrow',confidence:{margin:.2},tracking_quality:'usable',...extra});
test('regression: temporarily blocked event reoffers on first thinking token exactly once',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');time(1700);c.observe(event());assert.equal(c.events.get('e').state,'pending');
 requests[0].onChunk({thinking:'first'});assert.equal(c.events.get('e').state,'offered');assert.ok(c.pending);c.reconsider();c.observe(event());
 assert.equal(c.logs.filter(x=>x.type==='confirmation_offered').length,1);c.reject();c.observe(event());assert.equal(c.pending,null);assert.equal(c.events.get('e').state,'resolved');requests[0].finish();await task;
});
test('regression: late Yes revises completed backend, retains original, never aborts completed request',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'original'});time(1700);c.observe(event());time(1800);requests[0].finish();await task;
 time(2200);const adaptation=(await c.accept(), c.requestRevision());await flush();assert.equal(c.turn.last_adaptation.kind,'post_response_revision');assert.equal(requests[0].signal.aborted,false);assert.equal(c.turn.generations[0].content,'original');assert.equal(c.turn.last_adaptation.user_confirmation_ms,500);
 time(2300);requests[1].onChunk({thinking:'actual reasoning'});assert.equal(c.turn.last_adaptation.confirmation_to_first_adapted_token_ms,100);requests[1].finish();await adaptation;
});
test('retains during-generation events for post mode, expires unanswered and previous-turn events',async()=>{
 const {c,requests,time}=setup();c.settings.mode='post';const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'a'});time(1700);c.observe(event());assert.equal(c.pending,null);requests[0].finish();await task;assert.ok(c.pending);
 time(32000);c.reconsider();assert.equal(c.pending,null);assert.equal(c.events.get('e').state,'expired');assert.equal(c.turn.adaptations,0);
 const task2=c.send('Q2','gpt-oss:20b');c.observe(event());assert.equal(c.pending,null);requests[1].finish();await task2;
});
test('typing safeguard is reconsidered, blink and low evidence remain suppressed',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'a'});time(1700);c.typingUntil=2000;c.observe(event());assert.equal(c.pending,null);time(2100);c.reconsider();assert.ok(c.pending);c.reject();
 c.observe(event({id:'blink',overlaps_blink:true}));c.observe(event({id:'low',confidence:{margin:.01}}));c.reconsider();assert.equal(c.pending,null);requests[0].finish();await task;
});
test('regression: detector confidence refreshes initial, peak and final and clears low-margin block',async()=>{
 const tracker=createEventTracker();const detection=score=>({quality:'usable',expressions:Object.fromEntries(EXPRESSION_IDS.map(id=>[id,{score:id==='brow_furrow'?score:0,threshold:.2,detected:id==='brow_furrow',baseline:0}]))});
 tracker.update(detection(.23),1100);tracker.update(detection(.23),1133);const e=tracker.update(detection(.23),1166)[0];
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'a'});
 tracker.update(detection(.23),1400);tracker.update(detection(.23),1700);time(1700);c.observe(e);assert.equal(c.pending,null);
 tracker.update(detection(.6),1800);time(1800);c.observe(e);assert.ok(c.pending);assert.ok(e.peak_confidence.margin>.3);assert.ok(e.initial_confidence.margin<.05);
 tracker.update(detection(.4),1900);tracker.reset(2000);assert.ok(Math.abs(e.final_confidence.margin-.2)<1e-8);c.reject();requests[0].finish();await task;
});
test('regression: completed event and measurements survive until temporal NN window is ready',()=>{
 const m=JSON.parse(readFileSync(new URL('../emotion/models/manifest.json',import.meta.url)));const entry=m.models.find(x=>x.id==='nn_native');const model=JSON.parse(readFileSync(new URL('../emotion/models/'+entry.file,import.meta.url)));
 // Actual native channel contract, synthetic measurements only.
 const nativeNames=model.normalization.feature_names.filter((_,i)=>i%6===0).map(x=>x.replace(/([_:])(mean)$/, ''));
 const profile={profile_id:'p',native_features:Object.fromEntries(nativeNames.map(k=>[k,{mean:0,std:.01}]))};
 const frames=Array.from({length:85},(_,i)=>({timestamp:100+i*33,profile_id:'p',version:1,valid:true,raw:Object.fromEntries(nativeNames.map(k=>[k,i>30&&i<52?.4:0])),expressions:{}}));
 const buffer=new EventEvidence();const turn={id:1,started_at:1000},e=event({profile_id:'p',calibration_version:1,ended_at:1800});
 buffer.update([e],frames.filter(f=>f.timestamp<=1800),turn,1800);const retained=buffer.update([],frames.filter(f=>f.timestamp>1800),turn,2900)[0];assert.equal(retained.event.ended_at,1800);assert.ok(retained.frames.some(f=>f.timestamp<1000));
 const p=inferEvent(model,retained.event,retained.frames,profile);assert.equal(p.pending,undefined);assert.ok(Number.isFinite(p.feature_extraction_ms),JSON.stringify(p));assert.ok(Number.isFinite(p.nn_compute_ms));
 assert.equal(buffer.update([],[],{id:2,started_at:3000},3000).length,0);
});
test('paced display cannot prolong backend; late confirmation stops only buffered display',async()=>{
 const {c,requests,time}=setup();c.settings.feedbackAware=true;c.settings.displayWordsPerSecond=1;const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'one two three four'});time(1700);c.observe(event());requests[0].finish();await task;
 assert.equal(c.busy,false);assert.equal(c.turn.generations[0].backend_status,'complete');assert.equal(c.turn.generations[0].display_content,'');assert.ok(c.displayTimer);
 const adapted=(await c.accept(), c.requestRevision());await flush();assert.equal(c.turn.last_adaptation.backend_cancel_requested,false);assert.equal(c.turn.last_adaptation.buffered_display_interrupted,true);assert.equal(requests[0].signal.aborted,false);requests[1].finish();await adapted;c.stopDisplay();
});
test('normal default displays tokens immediately and confirmed streaming feedback cancels HTTP',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'real'});assert.equal(c.turn.generations[0].display_thinking,'real');time(1700);c.observe(event());const revised=(await c.accept(), c.requestRevision());await flush();assert.equal(requests[0].signal.aborted,true);assert.equal(c.turn.last_adaptation.kind,'mid_generation');assert.equal(c.turn.last_adaptation.onset_to_detector_ms,500);assert.equal(c.turn.last_adaptation.onset_to_offer_ms,600);requests[1].finish();await revised;await task;
});
test('backend done is authoritative even before transport cleanup resolves',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'complete answer'});time(1700);c.observe(event());requests[0].onDone({total_duration_ns:123});
 time(1800);const revised=(await c.accept(), c.requestRevision());await flush();assert.equal(requests[0].signal.aborted,false);assert.equal(c.turn.last_adaptation.kind,'post_response_revision');requests[0].finish();await flush();assert.equal(requests.length,2);requests[1].finish();await revised;await task;
});
test('blink overlap arriving after an offer prevents adaptation on Yes',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'reasoning'});time(1700);c.observe(event());c.observe(event({overlaps_blink:true}));await (await c.accept(), c.requestRevision());assert.equal(requests.length,1);assert.equal(requests[0].signal.aborted,false);requests[0].finish();await task;
});
test('interaction CSV rows preserve lifecycle and separate timing fields',async()=>{
 const {interactionRows}=await import('../llm/export.mjs');const rows=interactionRows({turns:[],events:[{type:'emotion_prediction',feature_extraction_ms:2,nn_compute_ms:1}],event_lifecycle:[{event_id:'e',state:'resolved',turn_id:1,initial_confidence:{margin:.1},final_confidence:{margin:.3}}]});
 assert.equal(rows.find(r=>r.record_type==='event_lifecycle').state,'resolved');assert.equal(rows.find(r=>r.type==='emotion_prediction').feature_extraction_ms,2);assert.doesNotThrow(()=>JSON.stringify(rows));
});
test('NN evidence stays evaluating until prediction, then offers only a non-abstained result',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'reasoning'});time(1700);c.observe(event({classifier_pending:true}));assert.equal(c.events.get('e').state,'evaluating');c.reconsider();assert.equal(c.pending,null);
 time(2800);c.observe(event({classifier_pending:false,inferred_emotion:'Confused',emotion_prediction:{detector_to_classifier_ms:1200,feature_extraction_ms:1,nn_compute_ms:.1}}));assert.equal(c.events.get('e').state,'offered');assert.equal(c.pending.timing.detector_to_classifier_ms,1200);c.reject();
 c.observe(event({id:'abstained',classifier_abstained:true}));assert.equal(c.events.get('abstained').state,'resolved');assert.equal(c.pending,null);requests[0].finish();await task;
});
test('two distinct confirmed reactions revise one question without a cooldown',async()=>{
 const {c,requests,time}=setup();const original=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'first'});time(1700);c.observe(event());const first=(await c.accept(), c.requestRevision());await flush();requests[1].onChunk({content:'revision one'});requests[1].finish();await first;await original;
 time(1800);c.observe(event({id:'second',timestamp:1800}));assert.ok(c.pending);const second=(await c.accept(), c.requestRevision());await flush();assert.equal(requests.length,3);assert.equal(c.turn.adaptations,2);requests[2].onChunk({content:'revision two'});requests[2].finish();await second;assert.equal(c.history.at(-1).content,'revision two');c.observe(event({id:'second',timestamp:1800}));assert.equal(c.pending,null);
});
test('emotion Yes alone never reprompts; declining revision preserves positive feedback',async()=>{
 const {c,requests,time}=setup();const labels=[];c.feedback=(p,yes)=>labels.push(yes);const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'Passage A'});time(1700);c.observe(event());await c.accept();assert.equal(c.pending.stage,'revision');assert.equal(requests.length,1);assert.equal(requests[0].signal.aborted,false);c.reject();assert.deepEqual(labels,[true]);assert.equal(c.logs.at(-1).type,'revision_declined');requests[0].finish();await task;
});
test('reprompt targets original onset display, not later text or confirmation-time text',async()=>{
 const {c,requests,time}=setup();const task=c.send('Q','gpt-oss:20b');time(1050);requests[0].onChunk({content:'Original visible passage.'});time(1400);requests[0].onChunk({content:' Later unseen-at-onset passage.'});time(1700);c.observe(event());assert.equal(c.pending.reaction_context.answer_window,'Original visible passage.');await c.accept();time(2000);requests[0].finish();await task;const revised=c.accept();await flush();assert.equal(c.turn.last_adaptation.reaction_context.answer_window,'Original visible passage.');assert.ok(requests[1].messages[0].content.includes('Focus the revision on this passage: "Original visible passage."'));requests[1].finish();await revised;
});
test('paced display context excludes backend text not revealed at onset',async()=>{
 const {c,requests,time}=setup();c.settings.feedbackAware=true;c.settings.displayWordsPerSecond=1;const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({content:'Buffered invisible answer'});time(1700);c.observe(event());assert.equal(c.pending.reaction_context.answer_window,'');await c.accept();c.reject();requests[0].finish();await task;c.stopDisplay();
});
test('automatic timing handles streaming and late reactions without selecting mid/post',async()=>{
 const {c,requests,time}=setup();c.settings.mode='auto';const task=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'reasoning'});time(1700);c.observe(event());await c.accept();const first=c.accept();await flush();assert.equal(requests[0].signal.aborted,true);requests[1].onChunk({content:'revision'});requests[1].finish();await first;await task;
 time(60000);c.observe(event({id:'late-auto',timestamp:60000,detection_start_time:59000}));assert.ok(c.pending);await c.accept();const second=c.accept();await flush();assert.equal(c.turn.last_adaptation.kind,'post_response_revision');assert.equal(requests[1].signal.aborted,false);requests[2].finish();await second;
});
