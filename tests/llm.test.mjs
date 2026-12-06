import test from 'node:test';
import assert from 'node:assert/strict';
import { InteractionController } from '../llm/controller.mjs';
function setup() {
  let clock = 1000; const requests = [];
  const c = new InteractionController({ now: () => clock, stream: request => new Promise(resolve => {
    requests.push({ ...request, finish: resolve }); request.signal.addEventListener('abort', resolve);
  }) });
  c.settings.mode='none'; // Explicit no-adaptation fixture; application default is automatic timing.
  const event = (extra = {}) => ({ id: `e-${clock}`, expression: 'brow_furrow', timestamp: clock, detection_start_time: clock - 500,
    duration_ms: 500, confidence: { margin: .2 }, tracking_quality: 'usable', ...extra });
  return { c, requests, event, time: n => clock = n };
}
const flush = () => new Promise(resolve => setImmediate(resolve));
test('normal chat separates thinking and answer; completed history excludes thinking', async () => {
  const { c, requests, event, time } = setup(); const task = c.send('Question', 'qwen3:8b');
  requests[0].onChunk({ thinking: 'reasoning', content: 'answer' }); time(2000); c.observe(event());
  assert.ok(c.pending); await (await c.accept(), c.requestRevision()); assert.equal(requests.length,1); requests[0].finish(); await task;
  assert.equal(c.turn.generations[0].thinking, 'reasoning'); assert.deepEqual(c.history, [{ role:'user',content:'Question' },{role:'assistant',content:'answer'}]);
});
test('post mode offers, rejects, then accepts a new event and retains comparison', async () => {
  const { c, requests, event, time } = setup(); c.settings.mode = 'post';
  const task = c.send('Question', 'qwen3:8b'); requests[0].onChunk({ content:'original' }); requests[0].finish(); await task;
  time(2000); c.observe(event()); assert.ok(c.pending); assert.equal(requests.length, 1); c.reject();
  time(3000); c.observe(event()); const adapted = (await c.accept(), c.requestRevision()); await flush();
  assert.equal(requests.length, 2); requests[1].onChunk({ content:'adapted' }); requests[1].finish(); await adapted;
  assert.equal(c.turn.generations[0].content, 'original'); assert.equal(c.history.at(-1).content, 'adapted');
});
test('mid-response aborts underlying request, ignores stale tokens, allows another confirmation after adaptation', async () => {
  const { c, requests, event, time } = setup(); c.settings.mode = 'mid'; c.settings.automatic = true;
  const original = c.send('Question', 'gpt-oss:20b'); requests[0].onChunk({content:'partial', thinking:'draft'});
  time(2000); c.observe(event()); await flush(); assert.equal(requests[0].signal.aborted, true);
  assert.equal(requests.length, 2); requests[0].onChunk({content:'STALE'}); assert.equal(c.turn.generations[0].content, 'partial');
  assert.equal(requests[1].model, 'gpt-oss:20b'); assert.ok(requests[1].messages[0].content.includes('partial'));
  requests[1].onChunk({content:'revised'}); c.settings.automatic=false; time(25000); c.observe(event()); assert.ok(c.pending); c.reject(); assert.equal(requests.length, 2);
  requests[1].finish(); await original; await flush(); assert.equal(c.history.at(-1).content,'revised');
  assert.equal(c.history.some(x => x.content === 'partial'), false);
});
test('safeguards reject initialization, old events, typing, blinks, low confidence and transient detections', () => {
  const { c, requests, event, time } = setup(); c.settings.mode='mid'; void c.send('Q','qwen3:8b');
  time(2000); c.observe(event()); assert.equal(c.pending,null); requests[0].onChunk({content:'a'}); assert.ok(c.pending); c.reject();
  for (const [i, extra] of [{ detection_start_time: 500 }, { overlaps_blink:true }, { confidence:{margin:.01} }, {duration_ms:100}].entries()) {
    c.observe(event({id:String(i),...extra})); assert.equal(c.pending,null);
  }
  c.typingUntil=5000; c.observe(event({id:'typing'})); assert.equal(c.pending,null); c.typingUntil=0;
  c.observe(event({id:'valid'})); assert.ok(c.pending); c.disable(); assert.equal(c.pending,null); void c.stop();
});
test('squint always asks, cooldown spans turns, manual stop never commits partial history', async () => {
  const { c, requests, event, time } = setup(); c.settings.mode='mid'; c.settings.automatic=true;
  void c.send('Q','qwen3:8b'); requests[0].onChunk({content:'a'}); time(2000);
  c.observe(event({expression:'squint'})); assert.ok(c.pending); assert.equal(requests.length,1);
  c.reject(); c.settings.cooldownMs=20000; c.lastAdapt=1900; c.observe(event({id:'cool'})); assert.equal(c.pending,null);
  await c.stop(); assert.equal(c.history.length,0); assert.equal(requests[0].signal.aborted,true);
});
test('stream errors remain visible and release send lock', async () => {
  const c = new InteractionController({stream:async()=>{throw new Error('offline');}});
  await c.send('Q','qwen3:8b'); assert.equal(c.busy,false); assert.equal(c.turn.generations[0].error,'offline'); assert.equal(c.history.length,0);
});

test('thinking-only streaming enables mid-response interruption before any answer text', async () => {
  const { c, requests, event, time } = setup();
  c.settings.mode = 'mid'; c.settings.automatic = true;
  const original = c.send('Question', 'gpt-oss:20b');
  requests[0].onChunk({ thinking: '', content: '' });
  time(2000); c.observe(event());
  assert.equal(c.turn.generations[0].status, 'initializing');
  assert.equal(c.turn.generations[0].first_token_at, undefined);
  assert.equal(c.logs.at(-1).reason, 'not_streaming_or_initializing');
  assert.equal(requests[0].signal.aborted, false);
  time(2100); requests[0].onChunk({ thinking: 'reasoning only', content: '' });
  assert.equal(c.turn.generations[0].status, 'interrupted'); // retained event re-evaluated on the first thinking token
  assert.equal(c.turn.generations[0].first_token_at, 2100);
  assert.equal(c.turn.generations[0].content, '');
  time(3000); await flush();
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(c.turn.generations[0].status, 'interrupted');
  assert.equal(c.turn.generations[0].content, '');
  assert.equal(requests.length, 2);
  requests[1].onChunk({ content: 'revised answer' });
  requests[1].finish(); await original; await flush();
  assert.equal(c.history.at(-1).content, 'revised answer');
});

test('unanswered and rejected emotion confirmations never cancel or reprompt', async () => {
  const { c, requests, event, time } = setup(); c.settings.mode='mid';
  const feedback=[]; c.feedback=(p,yes)=>feedback.push(yes);
  const task=c.send('Q','gpt-oss:20b'); requests[0].onChunk({thinking:'thinking only'});
  time(2000); c.observe(event()); await flush(); assert.ok(c.pending); assert.equal(feedback.length,0); assert.equal(requests.length,1); assert.equal(requests[0].signal.aborted,false);
  c.reject(); assert.deepEqual(feedback,[false]); assert.equal(requests[0].signal.aborted,false); requests[0].finish();await task;
});
test('confirmed emotion interrupts thinking-only generation', async () => {
 const {c,requests,event,time}=setup();c.settings.mode='mid';const feedback=[];c.feedback=(p,y)=>feedback.push(y);
 const original=c.send('Q','gpt-oss:20b');requests[0].onChunk({thinking:'draft'});time(2000);c.observe(event());
 const revised=(await c.accept(), c.requestRevision());await flush();assert.deepEqual(feedback,[true]);assert.equal(requests[0].signal.aborted,true);assert.equal(requests.length,2);requests[1].finish();await revised;await original;
});
