# Unwritten: Beyond the Prompt

**Sarah Holmes · CIS 5810 · Group 55**

Unwritten is a local, webcam-based interface that lets a large language model
respond to the user's facial reactions. The model only changes course when the
user explicitly confirms it should. MediaPipe tracks facial blendshapes in the
browser. A personalized detector turns them into expression events, and a small
neural network proposes an emotion (Neutral, Confused, Pleased, Surprised or
Frustrated). The user confirms or rejects that proposal. Only after a separate
confirmation does the app interrupt or revise the response from a local
**GPT-OSS 20B** model served by Ollama.

Everything runs on `localhost`. No webcam frames, images or raw blendshapes
are sent to the LLM or to any cloud service.

> The recognizer is trained on **one participant's posed, cue-labeled
> expressions**. It is a proof of concept for feedback-aware interaction, not a
> validated recognizer of genuine emotion. See [Limitations](#limitations).

---

## Contents

1. [Features](#features)
2. [System architecture](#system-architecture)
3. [Prerequisites](#prerequisites)
4. [Quick start](#quick-start)
5. [Using the application](#using-the-application)
6. [How it works](#how-it-works)
7. [Dataset and experimental results](#dataset-and-experimental-results)
8. [Testing and reproducibility](#testing-and-reproducibility)
9. [Repository structure](#repository-structure)
10. [Documentation](#documentation)
11. [Limitations](#limitations)
12. [Privacy](#privacy)
13. [Demo video and final report](#demo-video-and-final-report)

---

## Features

- **Split-screen Human × AI interface** (`unwritten.html`): chat with a local
  LLM on one side, with live facial analysis, a reaction timeline and
  presentation mode on the other.
- **Personalized guided calibration.** It records a neutral baseline plus
  deliberate trials of each expression and sets per-user thresholds. A
  dedicated blink detector keeps blinks from being mistaken for squints.
- **Eight engineered expression channels** (brow furrow, brow raise, smile,
  squint, mouth opening, frowning, lip pressing, eye widening), plus all
  **52 native MediaPipe blendshapes**.
- **Temporal feature extraction.** Six statistics per channel (48 engineered,
  312 native or 360 combined features), computed identically in Python
  (training) and JavaScript (live).
- **Selectable emotion inference:**
  - rule-based (default)
  - engineered, native or combined neural networks (bundled)
  - a custom model loaded from file
  - optional OpenFace comparison modes

  The native-blendshape network is the selected model.
- **Abstention.** The network can decline to predict when its evidence is
  weak. Uncertain, blink-overlapping or insufficient-history events never
  prompt the user.
- **User-confirmed LLM reprompting.** Every proposed emotion needs a Yes/No
  confirmation, and every revision needs separate consent. The app then either
  cancels the streaming request and regenerates, or revises an already
  completed answer.
- **Adaptive recalibration.** Feedback can produce proposed threshold updates.
  The user reviews them, and they are never applied automatically.
- **Exports.** Interaction, timing, calibration and adaptation records can be
  downloaded as JSON or CSV.

## System architecture

```
 Webcam ──► MediaPipe Face Landmarker (browser, CPU)
                │ 52 blendshapes / frame
                ▼
     Expression scoring (8 engineered channels)  ◄── personalized thresholds
                │                                     (guided calibration,
                ▼                                      adaptive recalibration)
     Event detector (persistence, duration, blink suppression, margins)
                │ expression event
                ▼
     Temporal features (1.7 s history, onset −1 s … +2 s)
                │
                ▼
     Emotion inference: rule-based │ NN (engineered/native/combined)
                │                  └─ optional OpenFace 3.0 comparison
                ▼
     "Did you feel Confused?"  ──Yes──►  "Revise the answer?"  ──Yes──►
                                                                    │
     Interaction controller ◄───────────────────────────────────────┘
       │  cancel stream + regenerate, or revise completed answer
       ▼
     Ollama (localhost:11434) · gpt-oss:20b, streaming thinking + answer
```

| Layer | Main files |
|---|---|
| Final app shell | `unwritten.html`, `unwritten/shell.mjs`, `unwritten/unwritten.css`, `serve.py` |
| Face tracking, expressions, calibration, events | `multi-expression/` (`detection.mjs`, `guided.mjs`, `blink.mjs`, `adaptive.mjs`, `events.mjs`, `config.mjs`) |
| Emotion features and inference | `emotion/inference.mjs`, `emotion/models/` |
| LLM interaction | `llm/controller.mjs` (state, safeguards, interruption), `llm/ollama.mjs` (streaming HTTP), `llm/ui.mjs`, `llm/adaptive-ui.mjs`, `llm/export.mjs` |
| Optional OpenFace provider | `openface/client.mjs`, `llm/openface-ui.mjs`, `openface-service/service.py` |
| Training pipeline | `training/` (`preprocess.py`, `features.py`, `ablation.py`, `export_models.py`) |

**OpenFace in the submitted version.** OpenFace 3.0 is optional and used
**only for comparison**. In *Hybrid* mode the native network proposes the
emotion. The OpenFace emotion, action units and an agree/disagree indicator
appear next to it for comparison. The two outputs are never averaged or fused.
A confidence-fusion variant was explored during development, but it worsened
results and is **not** part of the submitted code. See
[ADR 003](docs/adr/003-openface-hybrid-provider.md).

## Prerequisites

| Requirement | Needed for | Notes |
|---|---|---|
| **Python 3** | Running the app | `serve.py` uses only the standard library. |
| **Chrome or Edge** | Running the app | Webcam access requires `localhost` or HTTPS. |
| **Internet connection** | Running the app | MediaPipe Tasks Vision 0.10.32 and the Face Landmarker model are loaded from a CDN at startup. Nothing needs to be installed. |
| **Ollama** + `gpt-oss:20b` | LLM chat | <https://ollama.com/download>. The model download is large, and a GPU is recommended. |
| **Node.js** (22 used in CI) | Tests only | No npm dependencies. Uses the built-in `node --test`. |
| Python packages in `training/requirements.txt` | Retraining and the pipeline test only | NumPy, scikit-learn, Matplotlib, PyTorch. Recorded runs used torch 2.14.1 and NumPy 2.5.2. |
| OpenFace 3.0 (separate virtual environment) | Optional comparison modes | See [Optional: OpenFace](#optional-openface-30-comparison). |

## Quick start

```powershell
# 1. Get the LLM (one time)
ollama pull gpt-oss:20b

# 2. Make sure Ollama is running (Start menu app, or):
ollama serve

# 3. From the repository root, start the local web server
python serve.py          # or: py serve.py
```

Open **<http://localhost:8000/>**. It redirects to `unwritten.html`. Press
Ctrl+F5 once after updating files.

If the page reports that Ollama is unavailable, check `ollama list` and
<http://localhost:11434/api/tags>. If the browser is blocked by cross-origin
checks, quit the Ollama tray app and restart it with the page origin allowed:

```powershell
$env:OLLAMA_ORIGINS = "http://localhost:8000,http://127.0.0.1:8000"
ollama serve
```

Keep both servers local. `serve.py` binds to `127.0.0.1` only.

### Optional: OpenFace 3.0 comparison

OpenFace is not needed for the main workflow. If its service is not running,
the app behaves as if OpenFace were absent. To enable it:

1. Install OpenFace 3.0 in its **own virtual environment**, together with
   `fastapi`, `uvicorn`, `opencv-python` and PyTorch. See
   [ADR 003](docs/adr/003-openface-hybrid-provider.md) for the exact
   installation notes (`openface-test` installed with `--no-deps`).
2. In a separate terminal, start the service on `127.0.0.1:8765`:
   ```powershell
   <openface-venv>\Scripts\python.exe openface-service\service.py --weights <OpenFace-3.0>\weights --device cuda
   ```
   Use `--device cpu` if you have no CUDA GPU.
3. In the app, choose **OpenFace** or **Hybrid** under *Emotion inference*.

OpenFace 3.0 is licensed for academic, non-commercial research use only.

## Using the application

1. **Calibrate (Calibration tab).** Select **Start webcam** and allow camera
   access. Run the guided calibration: a relaxed neutral stage, then short
   cued trials of each expression and of normal blinking. Follow the on-screen
   cues. The resulting personalized profile is applied to live detection
   automatically. Facial events are not detected until calibration is done.
2. **Connect the LLM (Interaction tab).** The status in the top right should
   read *Local · Ollama connected*. Check installed models, select
   `gpt-oss:20b` and choose a thinking level (Low/Medium/High).
3. **Choose emotion inference.** Under *Emotion inference*, select **Native
   neural network** (the selected deployment model). Rule-based inference is
   the default. Engineered, combined, OpenFace and Hybrid are also available.
4. **Chat.** Send a question. Thinking and answer stream separately. Keep
   *Facial feedback* set to **Enabled — timing handled automatically**.
5. **React.** When a sustained facial reaction is detected, the *Facial
   Feedback* panel shows the detected expression, the network prediction (or
   an abstention), its uncalibrated confidence and the latency. You are asked
   whether you feel the proposed emotion:
   - **No** records the error. The response keeps streaming.
   - **Yes** records your confirmation. A separate prompt asks whether to
     revise the answer. If you accept, a response that is still generating is
     cancelled and regenerated for your reaction. A completed response is
     revised instead, and the original stays available for comparison.
6. **Review recalibration (optional).** After repeated detection errors, the
   app may suggest recalibration. Open the review, inspect the proposed
   threshold changes, then **Apply**, **Keep current** or recalibrate.
7. **Inspect and export.** *Technical details* shows raw scores, thresholds
   and predictions. The *Reaction timeline* lists recent events. The export
   buttons download interaction and timing records as JSON or CSV.

**Presentation mode:** use the top-right toggle, or open
`http://localhost:8000/unwritten.html#presentation`.
`#calibration` opens the Calibration tab directly.

## How it works

**Personalized calibration and detection.** Each expression score is a
weighted combination of MediaPipe blendshapes (`multi-expression/config.mjs`).
Guided calibration records a neutral baseline and positive trials for each
expression. Blink trials serve as negatives. For each expression it chooses
the threshold that maximizes frame-level F1 between the user's resting range
and their expression range. If the evidence is insufficient, it falls back to
the neutral mean + 3 SD. Events require persistence across frames and a
minimum duration. They also carry an uncertainty margin and are suppressed
during blinks. Details: [legacy guided-calibration notes](docs/LEGACY_EXPERIMENTS.md)
and [ADR 001](docs/adr/001-adaptive-emotion-calibration.md).

**Feature channels.** The model uses five base engineered signals (brow
furrow, brow raise, smile, squint, mouth opening) plus three supplemental
signals (frowning, lip pressing, eye widening), for eight channels in total,
alongside all 52 native blendshapes.

**Temporal features.** For each channel the pipeline computes the hold-window
mean, maximum and standard deviation, the change from the neutral baseline,
the time above the neutral mean + 3 × max(neutral SD, 0.01), and the peak
smoothed onset
velocity (100 ms causal moving average). In training these use the 2–4 s hold
of each 5 s trial. Live, the classifier waits for 1.7 s of history after an
event onset and uses frames from onset −1 s to onset +2 s, never future
frames. Python (`training/features.py`) and JavaScript
(`emotion/inference.mjs`) implementations match to 1e‑15 on recorded trials.

**Classifier and selection.** Three MLPs (input → 16 → 8 → 5, ReLU,
dropout 0.2, AdamW) were compared across five seeds against
logistic-regression and rule-based baselines. The **native-blendshape MLP**
was selected by mean validation macro F1. Its deployed checkpoint was then
chosen by validation macro F1 alone; test data selected neither. A
validation-fitted confidence threshold lets the network abstain. Confidence
values are raw softmax scores, **not** calibrated probabilities.

**Adaptive recalibration.** Confirmed and rejected reactions are replayed
through the actual event detector. A threshold update is proposed only when an
expression has at least three distinct usable feedback events with both
positive and negative evidence, and the weighted replay loss strictly
improves. The update stays a proposal until the user applies it. Versions can
be reverted. See [ADR 001](docs/adr/001-adaptive-emotion-calibration.md).

**Interaction timing.** The controller tracks every turn's lifecycle. A
confirmed reaction during streaming aborts the HTTP request and starts a fresh
request with the conversation history and a reference to the partial answer.
A late confirmation turns into a post-response revision instead. Later,
distinct reactions in the same turn can be confirmed again. See
[ADR 004](docs/adr/004-controller-timing.md) for timing definitions and
measurements.

## Dataset and experimental results

### Dataset

- **One participant**, 300 accepted posed trials of about 5 s each (60 per
  class, 89,961 numerical measurement samples). Trials were cued as Neutral, Confused,
  Pleased, Surprised or Frustrated.
- Six blocks of 50 trials, balanced at 10 per class per block. Blocks 1–3 were
  recorded at camera angle 1 and blocks 4–6 at angle 2, each with its own
  personalized calibration. Eleven rejected attempts are excluded from all
  analyses.
- **Split by block:** training blocks 1–4 (200 trials), validation block 5
  (50), test block 6 (50).
- The raw recordings (`Unspoken_Data/`) are **not included** in the
  repository, for privacy. The derived results, metrics and figures are
  included.
- Data were collected with the *Emotion Training Data Collection* tab of the
  legacy page `Unspoken_Calibration_Experiment.html`. See
  [Emotion classifier workflow](docs/EMOTION_CLASSIFIER.md) and
  [Supplemental calibration](docs/SUPPLEMENTAL_CALIBRATION.md).

### Five-seed ablation (GPU run, `training/ablation-results-gpu/`)

Mean ± sample SD over seeds 11, 22, 33, 44 and 55. All seeds share the same 50
test trials, so the SD reflects optimization variation, not variation between
participants.

| Model | Features | Val macro F1 | Test accuracy | Test macro F1 | Parameters |
|---|---:|---:|---:|---:|---:|
| NN engineered | 48 | 0.800 ± 0.062 | 0.836 ± 0.056 | 0.836 ± 0.056 | 965 |
| **NN native** | 312 | **0.956 ± 0.009** | **0.932 ± 0.034** | **0.932 ± 0.033** | 5,189 |
| NN combined | 360 | 0.897 ± 0.124 | 0.880 ± 0.079 | 0.869 ± 0.101 | 5,957 |
| LogReg engineered | 48 | 0.749 | 0.720 | 0.712 | 245 |
| LogReg native | 312 | 0.960 | 0.800 | 0.796 | 1,565 |
| LogReg combined | 360 | 0.960 | 0.820 | 0.815 | 1,805 |
| Rule-based | — | 0.304 | 0.200 | 0.258 | 0 |

The rule-based baseline abstains on most trials (test coverage 22%) and is
scored with abstentions counted as errors.

### Selected deployment checkpoint (CPU run, `training/ablation-results/`)

The model bundled with the app (`emotion/models/nn_native.json`) was exported
from the **CPU** run of the same five-seed protocol. That run's native-MLP
five-seed test macro F1 is 0.932 ± 0.039, consistent with the GPU run, and
`training/ablation-results-rerun/` reproduces it exactly.

| Checkpoint | Selected by | Val macro F1 | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|
| `nn_native_seed22`, epoch 14 | Validation macro F1 | 0.980 | 0.96 (48/50) | 0.960 |

Both test errors are near-confusions: one Pleased → Surprised and one
Frustrated → Confused. This single best checkpoint is an **optimistic**
estimate. The five-seed mean above is the fairer expectation of performance.
Full methods, CPU-run tables and limitations:
[docs/ABLATION_RESULTS.md](docs/ABLATION_RESULTS.md).

## Testing and reproducibility

Run from the repository root. In PowerShell, use `npm.cmd` if script execution
is restricted.

```powershell
npm test                    # Node unit tests (tests/*.test.mjs), synthetic data, no dependencies
npm run test:browser        # Drives the real UI in headless Chrome/Edge with synthetic frames
python -m unittest discover -s training -p test_pipeline.py -v   # Python feature/training pipeline
node tests/live-ollama.mjs  # Optional: live gpt-oss:20b streaming + cancellation (needs Ollama)
```

None of the automated
tests use a physical webcam, real MediaPipe inference or OpenFace accuracy.
Those require manual checks.

**Reproducing the ablation.** This needs the participant dataset, which is
excluded from the repository for privacy and is not distributed with it. The
committed results, metrics, checkpoints and figures in `training/` are the
recorded outputs of these commands.

```powershell
python -m pip install -r training/requirements.txt
python training/preprocess.py <session.json> --out training/processed-ablation
python training/ablation.py --out <new-output-dir>                    # CPU
python training/ablation.py --device cuda --out <new-output-dir>      # GPU; fails instead of falling back to CPU
cd training; python export_models.py --processed processed-ablation --results ablation-results --out ../emotion/models
```

Without the dataset, you can still run a fully synthetic smoke test of the
pipeline. See [EMOTION_CLASSIFIER.md §6](docs/EMOTION_CLASSIFIER.md#6-tests).
Synthetic outputs are not participant results.

## Repository structure

```
unwritten.html               Final application (entry point; / redirects here)
unwritten/                   App shell: layout, live analysis, timeline, presentation mode
serve.py                     Local static server (127.0.0.1, no caching)
llm/                         Ollama client, interaction controller, chat UI, adaptive review, exports
multi-expression/            Expression scoring, calibration, blink detection, events, adaptive thresholds
emotion/                     Feature extraction + NN inference; data-collection UI
emotion/models/              Bundled classifiers (engineered/native/combined) + manifest + parity fixtures
openface/, openface-service/ Optional OpenFace 3.0 client and localhost service
training/                    Preprocessing, features, ablation, export, pipeline tests
  ablation-results/          CPU run: source of the deployed checkpoint
  ablation-results-rerun/    CPU rerun (identical results)
  ablation-results-gpu/      GPU five-seed run
tests/                       Node unit tests; tests/browser/ headless UI harness
docs/                        Technical documentation and ADRs (below)
Unspoken_Calibration_Experiment.html, index.html, analyze_results.py,
make_report.py, example_SYNTHETIC/   Legacy experiments (see docs/LEGACY_EXPERIMENTS.md)
```

## Documentation

| Document | Contents |
|---|---|
| [LLM_SETUP.md](LLM_SETUP.md) | Ollama setup, interaction modes, safeguards, export fields |
| [docs/ABLATION_RESULTS.md](docs/ABLATION_RESULTS.md) | Dataset, features, models, full results and limitations |
| [docs/EMOTION_CLASSIFIER.md](docs/EMOTION_CLASSIFIER.md) | Recording, preprocessing, training and live use of the classifier |
| [docs/SUPPLEMENTAL_CALIBRATION.md](docs/SUPPLEMENTAL_CALIBRATION.md) | Retrospective calibration for the three supplemental channels |
| [ADR 001](docs/adr/001-adaptive-emotion-calibration.md) | Adaptive calibration and confirmed emotion feedback |
| [ADR 002](docs/adr/002-emotion-training-classifier.md) | Training data protocol and classifier methodology |
| [ADR 003](docs/adr/003-openface-hybrid-provider.md) | Optional OpenFace 3.0 comparison provider |
| [ADR 004](docs/adr/004-controller-timing.md) | Interaction controller timing and measurements |
| [docs/LEGACY_EXPERIMENTS.md](docs/LEGACY_EXPERIMENTS.md) | Earlier prototypes, pilot experiments and their instructions |
| [PRESENTATION_NOTES.md](PRESENTATION_NOTES.md) | Presentation notes |

Some older documents open the legacy page
(`Unspoken_Calibration_Experiment.html`) instead of `unwritten.html`. Their
technical content still applies. Machine-specific paths in them should be
replaced with your own.

## Limitations

- **One participant, posed expressions.** Labels are cues, not verified
  internal states. The model is not evidence of genuine or spontaneous emotion
  recognition, and generalization to other people is untested.
- **Small test set.** 50 test trials from a single block. A difference of a
  few trials is not statistically meaningful.
- **Camera angle is confounded with block and time.** Validation and test
  share an angle with training block 4, so cross-angle and cross-day
  generalization are untested.
- **Training and live windows differ.** Training uses fixed 2–4 s hold windows
  from a prompted protocol. Live inference uses event-relative windows.
- **Confidences are uncalibrated** softmax scores, and thresholds and safeguard
  defaults are heuristics.
- **Short answers** can finish before a reaction is detected and confirmed. In
  that case, the app revises the completed answer instead of interrupting it.
- **Manual testing only.** Automated tests use synthetic data. Real webcam
  behavior must be checked by hand.

## Privacy

- MediaPipe processes video in the browser. No images or video are saved or
  exported. Event review snapshots are kept only in tab memory, capped at 200,
  and excluded from exports.
- Only text goes to the LLM: the conversation plus high-level facial
  instructions (for example, a confirmed emotion), sent to Ollama on
  `localhost`. No frames or raw blendshapes are sent.
- **Exception: optional OpenFace modes.** When *OpenFace* or *Hybrid* is
  selected, up to three recent webcam frames per detected event are sent as
  JPEGs to the OpenFace service on `127.0.0.1`. They are processed in memory
  and never written to disk. Only numeric results are kept.
- Calibration profiles, chat logs and evaluation records stay in memory until
  you export them. Reloading the page clears them.
- The participant dataset is excluded from version control (`.gitignore`).
  Committed results refer to the participant only by the pseudonymous ID
  `participant-01`.
- Face-derived measurements are sensitive. Obtain informed consent before
  involving other participants.

## Demo video and final report

The demo video and final report are submitted separately through Gradescope.
