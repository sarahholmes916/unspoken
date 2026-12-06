# ADR 003: OpenFace 3.0 as an optional, comparison-only facial analysis provider

## Decision
Add OpenFace 3.0 (pretrained RetinaFace detector + multitask emotion/AU/gaze network) as a **secondary** provider next to MediaPipe. MediaPipe remains the continuous tracker and the personalized networks remain the only source of emotion proposals. OpenFace runs only on a MediaPipe expression event (hybrid/OpenFace modes) or an explicit "Analyze now" click, never continuously. User confirmation before adapting the LLM is unchanged. If the service is down, the app behaves exactly as before.

## Design
- `openface-service/service.py`: FastAPI on 127.0.0.1:8765 in an **isolated venv** (torch 2.14.1+cu130, `openface-test` installed with `--no-deps` because its pinned Pillow 9.4 fails to build). Weights load once at startup; `/health`, `/analyze` (1-5 base64 JPEG frames, one request at a time, `busy` otherwise). Frames are decoded in memory (`ArrayDetector` replaces the path-based reader); nothing is written to disk.
- `openface/client.mjs` + `llm/openface-ui.mjs`: a short-lived in-memory frame ring (6 s, sampled from the existing `#video` element, only while an OpenFace mode is selected) supplies up to three temporally spaced frames observed before the request; used frames are dropped. Cooldown (default 5 s) and no-overlap are enforced. Records hold numbers and metadata only and are exported as JSON/CSV.
- Hybrid mode uses the bundled native NN for proposals and shows NN emotion/confidence, OpenFace emotion, scores, action units, agreement, and per-stage latency.

## Inputs and vocabularies
MediaPipe NN: 52 blendshape time series, five classes (Neutral, Confused, Pleased, Surprised, Frustrated). OpenFace: cropped face pixels, AffectNet-8 labels (Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger, Contempt) and eight AU outputs (AU1, 2, 4, 6, 9, 12, 25, 26; raw regression outputs, not calibrated intensities). Mapping used only for the agree/disagree display: Neutral->Neutral (exact); Happy->Pleased, Surprise->Surprised, Anger->Frustrated (approximate); all else non-comparable. OpenFace has no Confused class. Distributions are never averaged or fused and no accuracy claim is made.

## Limitations
OpenFace output is a pretrained, population-level estimate of expression, not of internal emotion; no personalization; sees pixels so lighting/pose/occlusion matter. The 300-trial dataset has no images, so OpenFace was **not** run on it and no OpenFace accuracy figure exists. Evaluation = record posed cues via the panel (prompted cue, camera angle, both providers' outputs, latencies) and export numbers. License: OpenFace 3.0 is academic/non-commercial research use only.

## Commands
```
# OpenFace service (separate terminal)
C:\Users\sarah\Downloads\openface-work\.venv\Scripts\python.exe openface-service\service.py --weights C:\Users\sarah\Downloads\openface-work\repo\weights --device cuda
# Unspoken
cd C:\Users\sarah\Downloads\Unspoken_Full_Project\Unspoken && python serve.py    # http://localhost:8000
# Smoke test: <openface venv python> openface-service\smoke_test.py <image.jpg>
```
