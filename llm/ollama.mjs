export const MODELS = ['deepseek-r1:8b', 'qwen3:8b', 'gpt-oss:20b'];
const base = 'http://localhost:11434';
export async function installedModels() {
  const r = await fetch(`${base}/api/tags`, { signal: AbortSignal.timeout(5000) });
  if (!r.ok) throw new Error(`Ollama returned ${r.status}`);
  return (await r.json()).models.map(m => m.name);
}
// Direct local HTTP request: abort closes the Ollama stream itself, with no proxy buffering.
export async function streamChat({ model, messages, signal, onChunk, onDone = () => {}, thinkingLevel = 'high' }) {
  if (!MODELS.includes(model)) throw new Error('Select a supported local model');
  const r = await fetch(`${base}/api/chat`, { method: 'POST', signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages, stream: true, think: model === 'gpt-oss:20b' ? thinkingLevel : true }) });
  if (!r.ok) throw new Error((await r.text()).slice(0, 500));
  const reader = r.body.getReader(), decoder = new TextDecoder(); let buffer = '', done = false;
  function parse(line) {
    if (!line.trim()) return;
    const data = JSON.parse(line); if (data.error) throw new Error(data.error);
    if (!signal.aborted) onChunk({ thinking: data.message?.thinking ?? '', content: data.message?.content ?? '' });
    if (data.done === true && !done) { done = true; onDone({ total_duration_ns: data.total_duration ?? null, load_duration_ns: data.load_duration ?? null, eval_duration_ns: data.eval_duration ?? null }); }
  }
  try {
    while (true) {
      const part = await reader.read();
      buffer += decoder.decode(part.value, { stream: !part.done });
      let i; while ((i = buffer.indexOf('\n')) >= 0) { parse(buffer.slice(0, i)); buffer = buffer.slice(i + 1); }
      if (part.done || done) break;
    }
    parse(buffer);
    if (!done && !signal.aborted) throw new Error('Ollama stream ended before completion');
  } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
}
