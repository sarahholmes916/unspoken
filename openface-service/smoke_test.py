"""Usage: python smoke_test.py IMAGE.jpg [--port 8765]. Sends one image (from disk, by the test only) to the running service twice and checks that weights stay loaded."""
import base64, json, sys, urllib.request
img, port = sys.argv[1], (sys.argv[3] if len(sys.argv) > 3 else '8765')
def call(path, body=None):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode() if body else None, headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=60))
b64 = base64.b64encode(open(img, 'rb').read()).decode()
print('health', json.dumps(call('/health'))[:400])
for i in range(2):
    r = call('/analyze', {'frames': [b64]}); x = r['results'][0]
    print(f'call {i}: ok={r["ok"]} device={r.get("device")} status={x["status"]} emotion={x.get("emotion")} faces={x.get("faces")} frame_latency_ms={x.get("latency_ms", 0):.1f} total_ms={r["total_latency_ms"]:.1f}')
print('invalid:', call('/analyze', {'frames': ['not-an-image']})['results'][0]['status'])
print('weights_loads', call('/health')['weights_loads'])
