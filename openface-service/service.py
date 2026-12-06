"""Local OpenFace 3.0 inference service (localhost only). Frames are decoded and processed in memory; nothing is written to disk.

Run with the isolated OpenFace environment (see docs/adr/003-openface-hybrid-provider.md):
  <openface venv>/Scripts/python.exe openface-service/service.py --weights <OpenFace-3.0 clone>/weights --device cuda
"""
import argparse, base64, threading, time
import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from openface.face_detection import FaceDetector
from openface.multitask_model import MultitaskPredictor

# Labels as documented by the official README / demo2.py. AU outputs are the model's raw regression values (not calibrated intensities).
EMOTIONS = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger', 'Contempt']
AUS = ['AU1 - Inner Brow Raiser', 'AU2 - Outer Brow Raiser', 'AU4 - Brow Lowerer', 'AU6 - Cheek Raiser', 'AU9 - Nose Wrinkler', 'AU12 - Lip Corner Puller', 'AU25 - Lips Part', 'AU26 - Jaw Drop']
MAX_FRAMES = 5
STATE = {'ready': False, 'error': None}
LOCK = threading.Lock()  # one inference at a time; callers get "busy" instead of queueing


class ArrayDetector(FaceDetector):
    """The official detector reads a file path; this variant takes an in-memory BGR array so no image touches disk."""
    def preprocess_image(self, image, resize=1.0):
        img = np.float32(image)
        if resize != 1:
            img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
        img -= (104, 117, 123)
        return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device), image


def load(weights, device):
    from pathlib import Path
    w = Path(weights).resolve()
    import os; os.chdir(w.parent)  # the official RetinaFace config references ./weights/ relatively
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError(f'--device {device} requested but CUDA is unavailable (torch {torch.__version__}); not falling back to CPU')
    STATE['device'] = device
    STATE['detector'] = ArrayDetector(model_path=str(w / 'mobilenet0.25_Final.pth'), device=device)
    STATE['multitask'] = MultitaskPredictor(model_path=str(w / 'stage2_epoch_7_loss_1.1606_acc_0.5589.pth'), device=device)  # loaded once
    STATE['loads'] = STATE.get('loads', 0) + 1
    STATE['ready'] = True


def sync():
    if STATE['device'].startswith('cuda'):
        torch.cuda.synchronize()


def analyze_one(raw):
    out = {'status': 'ok'}
    try:
        image = cv2.imdecode(np.frombuffer(base64.b64decode(raw.split(',')[-1], validate=False), np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        image = None
    if image is None or image.size == 0:
        return {'status': 'invalid_image'}
    try:
        sync(); t0 = time.perf_counter()
        dets, _ = STATE['detector'].detect_faces(image)
        faces = [d for d in (dets if dets is not None else []) if d[4] >= STATE['detector'].vis_threshold]
        out['faces'] = len(faces)
        if not faces:
            sync(); return {'status': 'no_face', 'faces': 0, 'latency_ms': (time.perf_counter() - t0) * 1000}
        best = max(faces, key=lambda d: d[4]); x1, y1, x2, y2 = np.clip(best[:4].astype(int), 0, [image.shape[1], image.shape[0]] * 2)
        face = image[y1:y2, x1:x2]
        if face.size == 0:
            return {'status': 'no_face', 'faces': len(faces)}
        emotion, gaze, au = STATE['multitask'].predict(face)
        sync()
        p = torch.softmax(emotion, dim=1)[0].cpu().numpy()
        out.update(status='multiple_faces' if len(faces) > 1 else 'ok', detection_confidence=float(best[4]), emotion=EMOTIONS[int(p.argmax())], emotion_scores={e: float(v) for e, v in zip(EMOTIONS, p)},
                   action_units={a: float(v) for a, v in zip(AUS, au.flatten().cpu().numpy())}, gaze={'yaw': float(gaze.flatten()[0]), 'pitch': float(gaze.flatten()[1])}, latency_ms=(time.perf_counter() - t0) * 1000)
    except Exception as exc:  # inference failure must never take the service down
        return {'status': 'error', 'error': type(exc).__name__}
    return out


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origin_regex=r'^http://(localhost|127\.0\.0\.1)(:\d+)?$', allow_methods=['GET', 'POST'], allow_headers=['*'])


@app.get('/health')
def health():
    info = {'ready': STATE['ready'], 'device': STATE.get('device'), 'torch': torch.__version__, 'weights_loads': STATE.get('loads', 0), 'emotions': EMOTIONS, 'action_units': AUS,
            'note': 'AU values are raw model outputs; emotion vocabulary is the AffectNet-8 set, not Unspoken classes.'}
    if STATE.get('device', '').startswith('cuda'):
        info['gpu'] = torch.cuda.get_device_name(0); info['vram_total_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return info


@app.post('/analyze')
async def analyze(request: Request):
    if not STATE['ready']:
        return {'ok': False, 'reason': 'not_ready'}
    try:
        frames = (await request.json()).get('frames', [])
    except Exception:
        return {'ok': False, 'reason': 'bad_request'}
    if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
        return {'ok': False, 'reason': f'send 1-{MAX_FRAMES} frames'}
    if not LOCK.acquire(blocking=False):
        return {'ok': False, 'reason': 'busy'}
    try:
        t0 = time.perf_counter()
        results = [analyze_one(f) if isinstance(f, str) else {'status': 'invalid_image'} for f in frames]
        return {'ok': True, 'device': STATE['device'], 'results': results, 'total_latency_ms': (time.perf_counter() - t0) * 1000}
    finally:
        LOCK.release()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True); ap.add_argument('--device', default='cuda'); ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args()
    load(a.weights, a.device)
    uvicorn.run(app, host='127.0.0.1', port=a.port, log_level='warning')
