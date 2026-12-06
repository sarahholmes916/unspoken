// Opt-in real inference check. Requires installed gpt-oss:20b; never downloads models.
import assert from 'node:assert/strict';
import { installedModels, streamChat } from '../llm/ollama.mjs';
assert.ok((await installedModels()).includes('gpt-oss:20b'));
let content = '', thinking = '';
await streamChat({model:'gpt-oss:20b', messages:[{role:'user',content:'Reply with only OK.'}], signal:AbortSignal.timeout(120000), onChunk:c=>{content+=c.content;thinking+=c.thinking;}});
assert.ok(content.trim()); console.log('PASS local answer:',content.trim());
console.log(thinking ? 'PASS separate thinking field received' : 'INFO no separate thinking in this response');
const abort = new AbortController(); let tokens=0;
try {
  await streamChat({model:'gpt-oss:20b',messages:[{role:'user',content:'Explain neural networks in detail.'}],signal:abort.signal,onChunk:c=>{if(c.content||c.thinking){tokens++;abort.abort();}}});
} catch(e) { if(!abort.signal.aborted) throw e; }
assert.equal(tokens,1); assert.equal(abort.signal.aborted,true); console.log('PASS underlying HTTP stream cancelled at first token');
