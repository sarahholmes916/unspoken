// Usage: node openface-service/e2e_client.mjs IMAGE.jpg  (service must be running)
import { readFileSync } from 'node:fs';
import { OpenFaceClient, summarizeFrames, compareLabels } from '../openface/client.mjs';
const url = 'data:image/jpeg;base64,' + readFileSync(process.argv[2]).toString('base64');
const c = new OpenFaceClient(); console.log('health', (await c.checkHealth()).ready, c.health.gpu);
const res = await c.analyze([{ dataUrl: url }, { dataUrl: url }, { dataUrl: url }], { force: true });
const s = summarizeFrames(res.results);
console.log(res.ok, res.device, 'statuses', res.results.map(r => r.status), 'emotion', s?.emotion, 'service_ms', res.total_latency_ms.toFixed(1), 'round_trip_ms', res.round_trip_ms.toFixed(1));
console.log('AUs', Object.entries(s.action_units).map(([k, v]) => k.split(' ')[0] + '=' + v.toFixed(2)).join(' '), '|', compareLabels('Pleased', s.emotion));
