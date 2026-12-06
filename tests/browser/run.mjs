// Runs tests/browser/harness.html in headless Chrome/Edge against a local static server. Requires an installed browser.
// This exercises the real dashboard DOM wiring with SYNTHETIC frames. It does not test a webcam or MediaPipe.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('../../', import.meta.url)));
const types = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const candidates = [process.env.CHROME_PATH, 'C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean);
const browser = candidates.find(existsSync);
if (!browser) { console.error('No Chrome/Edge found. Set CHROME_PATH.'); process.exit(2); }

const server = createServer(async (req, res) => {
  const path = normalize(join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname)));
  if (!path.startsWith(root)) { res.writeHead(403).end(); return; }
  try { const body = await readFile(path); res.writeHead(200, { 'content-type': types[extname(path)] ?? 'application/octet-stream' }).end(body); }
  catch { res.writeHead(404).end('not found'); }
});
server.listen(0, '127.0.0.1', () => {
  const url = `http://127.0.0.1:${server.address().port}/tests/browser/harness.html`;
  execFile(browser, ['--headless=new', '--disable-gpu', '--no-first-run', `--user-data-dir=${join(process.env.TEMP ?? '/tmp', `unspoken-harness-${process.pid}-${Date.now()}`)}`, '--virtual-time-budget=120000', '--dump-dom', url],
    { maxBuffer: 64 * 1024 * 1024, timeout: 180000 }, (error, stdout) => {
      server.close();
      const match = /<pre id="out">([\s\S]*?)<\/pre>/.exec(stdout ?? '');
      if (!match) { console.error('No harness output.', error?.message ?? ''); process.exit(1); }
      const text = match[1].replace(/&quot;/g, '"').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
      let data; try { data = JSON.parse(text); } catch { console.error('Harness did not finish:', text.slice(0, 500)); process.exit(1); }
      for (const r of data.results) console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.ok ? '' : `  -> ${r.detail}`}`);
      console.log(`\n${data.results.filter(r => r.ok).length}/${data.results.length} browser checks passed`);
      process.exit(data.ok ? 0 : 1);
    });
});
