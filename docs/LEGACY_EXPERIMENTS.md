# Legacy experiments and development history

> **This file is historical.** It preserves the README as it grew across
> development iterations of *Unwritten: Beyond the Prompt* (formerly
> "Unspoken"). Several statements below were true only for an earlier
> iteration and are **superseded** by the final application documented in the
> [main README](../README.md). Most importantly, LLM integration **is**
> implemented in the final application. Statements such as "No LLM is called"
> or "does not yet automatically reprompt an LLM" describe the early
> prototypes only.
>
> The legacy pages remain runnable for reproducing these experiments:
> `index.html` (single-signal brow-furrow pilot) and
> `Unspoken_Calibration_Experiment.html` (multi-expression dashboard, guided
> calibration experiments and the Emotion Training Data Collection tab).
> Paths in this file are relative to the repository root unless they are links.

**Hybrid confidence fusion (explored, not submitted).** During development, a
late-fusion variant was tried: `0.7 × NN confidence + 0.3 × matching OpenFace
score`, gated at 0.75. It worsened results and is **not part of the submitted
repository**. In the submitted code, Hybrid mode uses the native NN for
proposals and shows OpenFace only as a side-by-side comparison. See
[ADR 003](adr/003-openface-hybrid-provider.md).

---

## Unwritten — Facial Feedback Prototype

**Main app:** run `python serve.py` and open `http://localhost:8000/` (redirects to `unwritten.html`, the split-screen Human × AI interface; add `#presentation` to the URL to start in presentation mode, or `#calibration` / `#training` / `#settings` for the other views). The original experiment page remains at `/Unspoken_Calibration_Experiment.html`.

**New: LLM Interaction tab.** See [LLM_SETUP.md](../LLM_SETUP.md) for local Ollama setup, Windows launch commands, all three facial-feedback modes, exports, and tests. Run `python serve.py` and open `http://localhost:8000/Unspoken_Calibration_Experiment.html`. The original experiments below remain available in the calibration tab.

This project provides a webcam-based MediaPipe Face Landmarker experiment, a **fixed-threshold baseline**, and a **first development iteration** using an 8-frame trailing average. It also exports metrics and creates a Google Docs–compatible report.

### 1. Run the interactive prototype

Unzip the project and open its folder in VS Code. From the terminal in this folder:

```bash
python3 -m http.server 8000
```

In Chrome, open **http://localhost:8000/index.html**. Then:

1. Select **Start webcam** and allow webcam access.
2. Select **Run guided experiment** (18 seconds neutral; eight relax/furrow trials; total 58 seconds + 3-second countdown).
3. Follow the on-screen cues. Avoid moving out of frame.
4. Once complete, take a screenshot of the score chart and results table.
5. Select **Download scored CSV**, **Download results JSON**, and **Download report paragraph**.

Camera frames are processed locally. The multi-expression dashboard retains up to 200 event snapshots in tab memory for review; snapshots are cleared on reload and excluded from exports. MediaPipe's library and model are fetched from the internet. No API key is required.

**Troubleshooting:** If `python3` isn't available, try `python -m http.server 8000` or `py -m http.server 8000`. Chrome usually requires **localhost or HTTPS** for webcam access. If camera permission is denied, enable access in browser/system settings. If the model fails to load, make sure the browser has internet access.

### 2. Baseline and first iteration

- **Signal:** `(browDownLeft + browDownRight) / 2` from MediaPipe blendshapes.
- **Baseline:** `signal > threshold`, with threshold initially 0.40.
- **Iteration:** `trailing average of 8 signal frames > same threshold`.
- **Measures:** precision, recall, false-positive frames, false-trigger episodes during rest, number of prompted trials detected, average time from screen cue to detected movement.
- **Reference labels:** the scripted cues, with the first 0.4 seconds excluded from frame-based accuracy. These are approximate and **not** independent annotations of actual movement onset.

### 3. Plot results in Python (optional)

Install the plotting package:

```bash
python3 -m pip install matplotlib python-docx
```

After downloading your real CSV into this folder, run:

```bash
python3 analyze_results.py webcam_facial_feedback.csv --out results
```

This generates `results/metrics.json`, `results/score_plot.png`, and `results/report_paragraph.txt`.

Then generate the report automatically using **your results**:

```bash
python3 make_report.py --results-json results/metrics.json --out My_Project_Report.docx
```

Alternatively, you can generate a report immediately using the JSON that the browser downloaded (without making a Python plot):

```bash
python3 make_report.py --results-json webcam_results.json --out My_Project_Report.docx
```

Use the actual downloaded JSON filename. Upload `My_Project_Report.docx` to Google Drive, open it using Google Docs, and edit as needed.

The included `Unspoken_Project_Report.docx` is already formatted, but its numeric results use **synthetic data** and are clearly marked as such. It is a draft, not a substitute for actual webcam testing.

### 4. Preview without camera

Click **Load synthetic example** to run a reproducible generated-signal preview of the detection/evaluation code. The included files in `example_SYNTHETIC/` are also artificial.

**Never submit or describe synthetic data as real observed facial-expression measurements.** Replace these data with your real webcam experiment results.

### 5. What's not in this first prototype

The system detects an intentional brow-lowering signal, not actual confusion, emotion, or user satisfaction. It **does not yet automatically reprompt an LLM**; that is the next development stage after validating facial measurements. LLM integration will require a separate chat UI and a safely managed API key/backend. User studies require appropriate consent.

Technical reference: [Google MediaPipe Face Landmarker for Web](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js).

---

## Multi-expression tracking (added)

### Implemented
- Scores for **brow furrow, smile, raised eyebrows, eye squint, mouth opening**, plus a derived **neutral** state, computed from MediaPipe blendshapes (`multi-expression/config.mjs` lists features and weights). Several expressions can be active at once.
- Fixed thresholds and **personalized thresholds** (neutral mean + 3 SD per expression, with a variance floor and validity checks) with a mode switch.
- Temporal events (3 consecutive decoded frames by default, configurable cooldown, measured timestamps, start/duration, one event per sustained expression).
- Tentative reaction hypotheses, optional user self-report panel (stored separately from model output), and `generateLLMContext()` with a mock preview. **No LLM is called.**
- Guided multi-expression experiment with precision/recall/confusion matrices (against *prompted* labels, which are not verified ground truth) and JSON/CSV export.
- The original eyebrow experiment and its CSV/JSON export are unchanged (default fixed threshold is 0.15, matching the pilot data).

### Launch on Windows
```powershell
cd path\to\Unspoken
python -m http.server 8000      # or: py -m http.server 8000  /  npm run serve
```
Open **http://localhost:8000/Unspoken_Calibration_Experiment.html** in Chrome (camera access needs localhost or HTTPS; MediaPipe is fetched from a CDN, so internet is required). Opening the file directly via `file://` will not load the multi-expression modules.

### Use
1. **Start webcam** and allow access. Landmarks and all scores update live in section 06.
2. **Calibrate:** hold a relaxed neutral face and click *Quick neutral-only calibration (5 seconds)*. It never runs automatically. Expressions whose calibration looks unreliable (too few frames, noisy, high baseline) are flagged and stay *uncertain* in personalized mode.
3. Pick *Fixed* or *Personalized* thresholds. Adjust persistence/cooldown if desired (changing them resets event tracking).
4. **Experiment (section 08):** choose prompted expressions, rounds and cue length, then *Run*. Follow the cues. Download the full session JSON, per-recording frames CSV, or events + feedback CSV.
5. Optional: tick *Show optional interpretation feedback* in section 07 to self-report what an event meant.

### Reading predictions
Scores are unitless blendshape coefficients, **not emotion probabilities**. Status is *detected*, *not detected* or *uncertain* (missing face/features, no valid calibration, or within 0.01 of the threshold). A missing face is never treated as neutral. Interpretations ("possible need for clarification", etc.) are hypotheses only.

### Tests
```powershell
npm test      # node --test, no dependencies (see the guided section below for counts)
```
Covers extraction, scoring, simultaneous detection, calibration safeguards, persistence/cooldown, face loss, interpretation, feedback, LLM context, protocol/metrics/CSV, and eyebrow-export compatibility. **Live webcam, MediaPipe, and the dashboard DOM are not covered by automated tests** and need manual verification in Chrome.

### Connecting to Ollama later (gpt-oss-20b)
Call `generateLLMContext(event, feedback, conversationContext)` (`multi-expression/reactions.mjs`) and place the returned JSON in the prompt for a local Ollama server (default `http://localhost:11434/api/chat`, model `gpt-oss:20b`). The facial modules need no changes. `automatic_reprompt_allowed` is `false`: let the user confirm before changing responses.

### Known limitations
Default thresholds are exploratory, not validated. Prompted labels are proxies. Recordings live in the tab until exported. Eyebrow-only and multi-expression calibrations are separate. The multi-expression dashboard has only been verified through unit tests on synthetic inputs.


---

## Guided expression calibration, blink detection and independent testing (added)

### What was added
- **Guided two-stage calibration** (section *06b* of the page): Stage A is 10 s of relaxed neutral face; Stage B is 3 trials each of normal blinking, squint, smile, raised eyebrows, brow furrow and mouth opening (2 s holds, 2.5 s rests, 1 s "get ready" lead-in; trials are interleaved by round). Pause/Resume, Restart and Cancel are available. Nothing is recorded until you press **Start**, and a 3-second countdown precedes recording.
- **Dedicated blink detector** (`multi-expression/blink.mjs`), separate from squint.
- **Trial-based personalized thresholds**, stored in versioned calibration **profiles** that can be exported/imported as JSON and recalibrated per expression.
- **Three threshold methods** you can switch between: *Fixed*, *Neutral-only* (the original mean + 3 SD), and *Trial-based*. The active method and profile are always shown above the score cards.
- **Test calibration**: a fresh guided recording that is replayed through all three methods, with precision/recall/F1, false-positive rates, latency, confusion matrices and blink-versus-squint results.
- Events now include calibration method, threshold, tracking quality, blink overlap and an evidence-margin indicator. Blink events are logged but never reaction-eligible.
- The original eyebrow experiment and the 5-second neutral-only calibration (now labelled *Quick neutral-only calibration*) still work and their exports are unchanged.

### Launch on Windows
```powershell
cd path\to\Unspoken
python -m http.server 8000          # or: py -m http.server 8000  /  npm run serve
```
Open **http://localhost:8000/Unspoken_Calibration_Experiment.html** in Chrome, then **Start webcam**.

### How guided calibration works
1. Start the webcam, scroll to *06b / Guided expression calibration*, press **Start guided calibration**.
2. Follow the cue box: current stage, expression, trial number, seconds remaining, progress bar and the next instruction. Pausing and resuming repeats the interrupted step so a trial is never stitched across a pause.
3. When finished, a **new profile** is saved and selected (existing profiles are never overwritten). The table shows, for every expression, the fixed threshold, the neutral-only threshold, the trial-calibrated threshold and the status (*Complete*, *Provisional*, *Pending*). Blink calibration is reported separately.
4. In *Threshold mode*, choose **Trial-based calibration** to use it. The choice is not switched for you.
5. **Recalibrate one expression** collects only that expression's trials (squint also repeats blink trials) and saves a derived profile, reusing the neutral statistics.
6. **Export active profile JSON** / **Import profile** move profiles between sessions. Profiles hold blendshape statistics only (no images or video) and stay local.

### Why both neutral and expression trials
A neutral-only threshold (mean + 3 SD) only knows how *you rest*. It cannot tell whether your smile ever reaches that threshold, or whether a subtle expression is far below a generic fixed value. Trials supply positive examples, so the threshold can be placed between your resting range and your actual expression range. Blink trials act as negatives (so blinking is not learned as squinting).

### How personalized thresholds are calculated
Per expression, the score is the weighted blendshape mean in `config.mjs`.
- **Positives:** hold frames after a 400 ms reaction-latency grace period.
- **Negatives:** the neutral stage, rest frames after a 600 ms release transition, and blink-trial frames. Other expressions' holds are excluded from both groups, because simultaneous expressions are allowed.
- **Objective:** maximize frame-level F1 over a 0.01 grid; if several thresholds tie, the median tied threshold is used (so it sits mid-plateau).
- **Validation inside calibration:** leave-one-round-out (trial-level folds, never random frames). This is an internal check and is labelled "not independent test accuracy".
- **Provisional fallback:** if there are fewer than 2 positive trials, fewer than 20 positive or 60 negative frames, F1 below 0.6 or no separation, the neutral-baseline threshold is kept and the expression is marked *Provisional* (or *Pending* if there is no valid neutral baseline either).

### Blink versus squint
- The blink signal is the mean of `eyeBlinkLeft`/`eyeBlinkRight`; both eyes must be closing (a wink is not a blink). An episode starts at 0.45 and ends below 0.30 (hysteresis), using real frame timestamps.
- Duration 100–400 ms: **blink** event. Under 100 ms: rejected as noise. Over 400 ms: **eye closure** event. A tracking loss or a timestamp gap discards the episode.
- A squint becomes an event only after 3 persistent frames **and** at least 500 ms. While a blink is in progress (and for 150 ms after) squint accumulation is frozen: a blink cannot create a squint event, but a sustained squint merely interrupted by a blink survives and is flagged `overlaps_blink` with low evidence level.
- All of these limits are **configurable initial heuristics, not validated biological cutoffs**. Trial-based mode may lower the blink onset threshold if your blinks are weaker.

### Running an independent test
After calibrating, press **Start independent test**. It records a *new* session (5 s neutral, then 3 trials of each), keeps the profile that was active at its start, and compares fixed, neutral-only and trial-based detectors on that single recording. A test is labelled *independent* only if its session was not used to build the profile. The report gives frame-level precision, recall, F1 and false-positive rates (transition frames removed, with the removed counts and untrimmed F1 shown alongside), trial-level detection and latency, a multi-label expression confusion matrix, and blink-vs-squint counts. Prompted labels are approximate, not verified ground truth.

### Export
- Full JSON (section 08): now also includes `guided` (profiles, sessions with every frame's raw blendshapes, timestamps, trial ids and prompted labels, test results), `blink_events`, `blink_config`.
- Section 06b: active profile JSON, calibration frames CSV, test frames CSV, test results JSON.
- Existing eyebrow CSV/JSON exports are unchanged.

### Tests
```powershell
npm test                 # 67 unit tests (Node built-in runner, no dependencies, synthetic data only)
npm run test:browser     # 30 checks driving the real dashboard in headless Chrome/Edge with synthetic frames
```
Synthetic sequences only exercise code paths; their scores say nothing about real accuracy. The browser harness does **not** exercise a webcam or MediaPipe.

### Connecting to Ollama later
Unchanged contract: `generateLLMContext(event, feedback, conversation)` now also returns `layers` (observed movement / possible interpretation / user-confirmed reaction), `event_quality`, and `ignored_for_prompting` (true for blinks and eye closures). Only the user-confirmed layer is confirmed feedback; uncertain or blink events never authorize reprompting.

### Known limitations
- Thresholds are learned from one short, single-user session of *prompted* expressions; they can overfit and do not generalize to spontaneous expressions or other users.
- The test set is small (3 trials per category), so metrics are noisy. Latency includes human reaction time.
- Real MediaPipe blendshape behavior (for example, how much `eyeSquint` rises during a blink) was not measured; all synthetic data are idealized.
- Blink duration at low or irregular frame rates is limited by frame spacing; episodes shorter than one or two frames can be missed.
- Rest windows contain natural blinks and other incidental movement; blinks are not counted as errors but other movement is.
- Recordings and profiles live in the tab until exported.

### Reviewing event photos
Part 7 captures a mirrored snapshot when an expression event is confirmed. Click a thumbnail to review the larger photo and answer Yes or No to whether the detected expression is correct; add an optional note before answering. These reviews are saved separately from inferred reactions and do not alter experiment metrics. Photos remain only in tab memory (latest 200); older events retain their feedback even after their photo is discarded. JSON and CSV exports contain feedback, never photos.

The threshold mode selector is in part 8, above the experiment controls. It also controls live tracking in part 6 and events in part 7. Select neutral-only or guided trial-based calibration after calibrating in part 6.

### Adaptive calibration and confirmed emotion feedback

The LLM tab now asks Yes/No before emotion-driven adaptation and includes a **Did we miss something?** panel. Manual emotions are explicit self-reports; facial movements are only candidate evidence. **Give more detailed feedback** exposes movement corrections, a score-history plot, alternative segments and peak-time selection. Adaptive calibration requires explicit review/apply and never silently changes thresholds.

See [ADR 001: adaptive calibration](adr/001-adaptive-emotion-calibration.md) for pipeline figures, exact localization and threshold optimization formulas, weights/defaults, versioning, privacy, evaluation separation and the full manual test procedure. Fixed, neutral-only and guided-trial modes remain available alongside adaptive personalized mode.

### Emotion training data collection and neural classifiers

A third tab, **Emotion Training Data Collection**, records six balanced blocks (300 accepted five-second trials) after existing guided personalized calibration. It preserves all 52 MediaPipe channels, the five unchanged engineered signals, calibration recordings and trial metadata. JSON export supports resuming incomplete sessions.

Follow [the complete recording/training/live-inference instructions](EMOTION_CLASSIFIER.md). [ADR 002](adr/002-emotion-training-classifier.md) documents the methodology, equations, six pipeline/protocol figures, model architectures, evaluation and limitations. The classifier targets Neutral, Confused, Pleased, Surprised and Frustrated; posed cue labels are not verified genuine emotions. Natural interaction feedback remains a separate dataset.

Quick commands after recording your complete JSON export (run inside `Unspoken`):

```powershell
python training/preprocess.py "C:\path\to\YOUR_SESSION.json" --out training/processed
python training/train.py --processed training/processed --out training/results --seed 42 --epochs 100
python training/verify_export.py training/results
```

Load `training/results/selected-model.json` in LLM Interaction and choose **Learned neural network inference**. Existing rule-based inference, calibration modes, manual feedback, thinking-effort selection and mandatory confirmation remain available. Software smoke artifacts under `training/synthetic-test/` are synthetic, not participant results.

### Supplemental calibration for existing recordings

Use [Supplemental calibration instructions](SUPPLEMENTAL_CALIBRATION.md) to record Camera Angle 2 (blocks 4–6) first, then Camera Angle 1 (blocks 1–3), without repeating emotion trials. Independent profiles support retrospective enrichment and review-gated 48-feature preprocessing. Original recordings remain unchanged. The instructions identify the remaining live/adaptive integration work; do not start participant training before reviewing the verification report.

### Neural-network ablation and live classifier selection (added)

Three temporal-feature representations (8 engineered signals = 48 features, 52 native blendshapes = 312, combined = 360) were compared with five seeds each, plus logistic-regression and rule-based baselines. Full methodology, results and limitations: [docs/ABLATION_RESULTS.md](ABLATION_RESULTS.md). On the single-participant, posed dataset the native-blendshape network had the best validation macro F1 (0.964 +/- 0.017) and test macro F1 0.933 +/- 0.039; this is not evidence of genuine emotion recognition.

In the LLM tab, **Emotion inference** selects rule-based (default), engineered, native or combined classifiers (bundled in `emotion/models/`). The panel shows the classifier, predicted emotion, uncalibrated confidence and latency; predictions still require user confirmation. Train on a CUDA GPU with `training/.venv-gpu\Scripts\python.exe training/ablation.py --device cuda --out <new dir>`; `--device cuda` raises instead of silently using the CPU.

Run: `python serve.py` then open http://localhost:8000. Tests: `npm test`, `npm run test:browser`, `python training/test_pipeline.py`.

### Controller timing and feedback-aware display

Controller timing fixes preserve completed expressions for neural inference, refresh expression confidence, retry temporarily blocked events, and revise completed answers when confirmation arrives late. Normal backend generation and token display remain unrestricted. The optional **Feedback-aware display experiment** reveals actual received text at a configurable word rate; it cannot extend actual reasoning or the backend interruption window.

See [ADR 004: pipeline diagram, timing definitions, measured latency breakdown, and manual test steps](adr/004-controller-timing.md). The LLM Interaction timing panel and JSON/CSV exports distinguish backend cancellation from buffered-display interruption. No models were retrained or datasets/experimental results changed. Actual webcam and human confirmation latency still require a real trial.
