# ADR 002: Local emotion-reaction collection and temporal neural classifiers

Date: 2026-12-05
Status: Implemented; participant collection and real-webcam validation pending.

## Decision and scope

Add a third collection tab, reproducible Python preprocessing/training/evaluation, and optional browser neural inference. Reuse the existing MediaPipe webcam, expression equations, guided calibration, temporal detector, adaptive history and confirmation-based LLM controller. A neural model interprets movement events; it does not replace the detector or silently change thresholds. OpenFace is a future separate provider, not an implemented dependency.

Targets are exactly `Neutral=0`, `Confused=1`, `Pleased=2`, `Surprised=3`, `Frustrated=4`. The canonical contract is `emotion/schema.json`; automated tests check the JavaScript copy in `schema.mjs`. Existing legacy emotion feedback categories outside this classifier vocabulary remain separate from its five-class training dataset. Posed cues are labels for deliberately performed reactions, not proof of genuine feelings.

### Figure 1: Complete collection and training pipeline

```mermaid
flowchart LR
  Camera[One webcam / MediaPipe tracker] --> Calibration[Existing guided personalized calibration]
  Calibration --> Profile[Neutral statistics: 52 channels + 5 expressions]
  Profile --> Collection[6 randomized balanced blocks]
  Camera --> Collection
  Collection --> Raw[Local JSON: complete signals + profiles + rejected attempts]
  Raw --> Quality[Schema, tracking and phase validation]
  Quality --> Features[30 engineered or 312 native temporal features]
  Features --> Split[Blocks 1–4 train / 5 validation / 6 test]
  Split --> Scale[Fit standardization on training only]
  Scale --> Models[Two neural networks + two logistic baselines]
  Models --> Selection[Validation macro F1 selects neural model]
  Selection --> Test[Final held-out comparison and figures]
  Selection --> Export[Weights + extraction contract + normalization]
  Export --> Browser[Local JavaScript inference]
```

## Calibration and data provenance

Collection requires a valid existing guided profile, neutral expression statistics, all 52 native neutral means/SDs with at least 30 samples spanning four seconds, non-pending guided thresholds for all five movements, and the original calibration recordings. Complete or explicitly provisional guided thresholds are accepted; their quality remains visible. Provisional thresholds retain the existing neutral fallback. Imported statistical profiles without source recordings cannot satisfy this requirement; repeat guided calibration.

The existing neutral formula and guided F1 threshold search are unchanged. `calibrateNeutral` now also summarizes all native channels. Native statistical coverage is checked without treating large means in otherwise valid native channels as failed expression calibration. Existing expression calibration validity still applies.

A collection stores calibration bundles keyed by `profile_id@version`, including profile definitions, original recording frames, detector configuration, selected method and thresholds. Each trial and frame references its bundle. A snapshot is frozen while recording. At optional block breaks, the user may repeat calibration and use the new bundle for the next block. Paused trials resume with the saved bundle; they are not stitched across interruptions. Collection/calibration/legacy experiments cannot run concurrently. Starting collection from fixed mode uses the guided personalized thresholds in its frozen bundle.

No webcam images/video are saved by this feature. Existing transient event-photo capture is disabled while a collection session exists. Raw signals and metadata stay in browser memory until explicitly downloaded; no data is uploaded.

## Protocol and state machine

Six blocks of 50 accepted trials contain 10 of each class. A seeded Fisher–Yates shuffle randomizes each block reproducibly. A rejected slot retains its original cue and block and is repeated; rejected attempts remain in the export. The target is 60 accepted trials per class, 300 total. Five seconds × 300 = 25 minutes, excluding calibration, breaks and retries.

### Figure 2: Five-second timing and trimming

![Five-second recording protocol](../figures/emotion-protocol.png)

All five seconds are preserved. Only 2–4 seconds supply magnitude statistics. The first second is neutral, the second transitions toward the cue, two seconds hold the reaction, and the last second relaxes. Instructions encourage varied intensity and different plausible facial movements; Neutral includes natural blinking and minor movement.

State transitions: idle → recording → optional block break → recording → complete. Pause, Stop, camera loss, changing away from the collection tab, or hiding the page reject the partial attempt and preserve prior accepted trials. Resume repeats the unfinished slot. Exporting during a trial includes its partial copy as rejected; the live session can continue. Import validates the contract and restores a paused session with its saved calibration. Export after each block is recommended; downloads are explicit rather than silent filesystem writes.

Automatic rejection is based only on data quality: at least 50 valid full-trial frames, 80% valid tracking, at least 20 stable frames spanning 1,600 ms, at least 4,500 ms full valid coverage, and no valid-frame gap over 500 ms. Missing channels count as invalid tracking. Detector misses or disagreement with a cue never cause rejection. Manual rejection records a separate reason.

### Figure 3: Signals, thresholds and retained interval

![Illustrative expression signals, not participant measurements](../figures/emotion-example-signals.png)

The review UI plots all five engineered signals or a selected native channel, with phase shading, personalized thresholds, cue label, acceptance/rejection, and detected-event metadata. Invalid intervals break plotted lines. The PNG above is explicitly illustrative; real trial plots come from the exported recordings.

## Channels and expression equations

`schema.json` enumerates the exact 52 native names in MediaPipe order, including `_neutral` (not `tongueOut`). Source: [MediaPipe blendshape channel definition](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc). The [Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?hl=en) documents the 52-score output. Native values are retained without rounding; missing values are explicit nulls.

Engineered feature ordering and equations reuse `scoreExpression`:

| Signal | Existing calculation |
|---|---|
| `brow_furrow` | 0.5 browDownLeft + 0.5 browDownRight |
| `raised_eyebrows` | (browInnerUp + browOuterUpLeft + browOuterUpRight) / 3 |
| `smile` | 0.35 mouthSmileLeft + 0.35 mouthSmileRight + 0.15 cheekSquintLeft + 0.15 cheekSquintRight |
| `squint` | 0.5 eyeSquintLeft + 0.5 eyeSquintRight |
| `mouth_opening` | jawOpen |

Multi-expression detection has no extra numeric score smoother, so recordings preserve `smoothed_expression_scores: null` and name that fact. MediaPipe's own configured tracking behavior and the legacy brow experiment's moving average remain unchanged. A separate causal smoother is applied during temporal feature extraction; it does not redefine the detector's scores.

Per frame: epoch and trial-relative timestamps, phase, all native scores, five engineered scores, available smoothing metadata, thresholds, nullable detected states, blink status, tracking validity, temporal/suppression state and calibration identity. Trial records additionally retain events and onset/offset fields as available. Thresholds, event decisions, cue names, trial IDs and block numbers are metadata, never neural input features.

## Reproducible feature extraction

Python and JavaScript implement the same contract. For each signal x(t), use its corresponding trial-profile neutral mean μ and population SD σ. Stable samples H have 2000 ≤ t < 4000 ms. Valid frames preserve their actual timestamps. Let θneutral = μ + 3 max(σ, 0.01); this follows the neutral variability principle without importing detector threshold decisions as model inputs.

1. `mean = Σ x / |H|` over H.
2. `max = max(x)` over H.
3. `std = sqrt(Σ(x − mean)² / |H|)` over H.
4. `baseline_delta = mean − μ`.
5. `duration_s = Σ Δt × I(previous score > θneutral)` over full available recording, using left-continuous intervals and Δt in seconds; intervals longer than 200 ms are excluded.
6. `onset_velocity = max(0, Δ causal_mean / Δt)` before the stable interval ends. Causal mean uses samples in the preceding 100 ms; a gap over 200 ms resets its history. No derivative bridges a large tracking gap.

Invalid frames do not contribute values. Missing values are not zero-imputed. Magnitude features require 20 valid stable samples spanning 1.6 seconds. Full transition/relaxation recordings remain available for rerunning feature extraction.

### Figure 4: Time series to vectors

```mermaid
flowchart LR
  Raw[Full timestamped movement signal] --> Hold[Stable 2–4 s samples]
  Hold --> Magnitude[Mean / max / population SD]
  Neutral[Profile neutral mean and SD] --> Delta[Mean minus neutral baseline]
  Hold --> Delta
  Raw --> Duration[Time above neutral variability criterion]
  Raw --> Velocity[Maximum causal smoothed positive velocity]
  Magnitude --> Six[Six features per channel]
  Delta --> Six
  Duration --> Six
  Velocity --> Six
  Six --> E[5 engineered channels × 6 = 30]
  Six --> N[52 native channels × 6 = 312]
```

Feature names are `channel:statistic` in the explicit schema order. The complete dataset shapes are 300×30 and 300×312, with the same 300 labels and trial IDs. Python validates source schema, frame order, phase boundaries, profile linkage and class counts before extraction. Rejected trials are excluded, and insufficient-quality accepted trials are flagged. By default preprocessing requires all six balanced blocks. `--allow-incomplete` is diagnostic and still requires all three partitions; production training requires all classes in each partition.

Split by block: 1–4 train (200, 40/class), 5 validation (50, 10/class), 6 test (50, 10/class). No frame-level random split. Standardization z=(feature−training mean)/training SD uses only training rows. Constant feature scales become 1. Both representations use identical rows. Source SHA-256 and trial/split IDs are saved; training rejects a source file changed since preprocessing.

## Models, selection and results

### Figure 5: Neural architectures

```mermaid
flowchart LR
  E[30 engineered inputs] --> E1[Linear 16 / ReLU / Dropout 0.2]
  E1 --> E2[Linear 8 / ReLU / Dropout 0.2]
  E2 --> E3[Linear 5 logits]
  N[312 native inputs] --> N1[Linear 16 / ReLU / Dropout 0.2]
  N1 --> N2[Linear 8 / ReLU / Dropout 0.2]
  N2 --> N3[Linear 5 logits]
```

NN1 has **677** trainable parameters: (30×16+16)+(16×8+8)+(8×5+5). NN2 has **5,189**: (312×16+16)+(16×8+8)+(8×5+5). Both train on CPU with ReLU, dropout 0.2, AdamW (learning rate .001, weight decay .01), batch size 16, cross-entropy, maximum 100 epochs, patience 10 and validation macro F1 checkpoint selection. Python, NumPy and Torch seeds are set; Torch uses deterministic operations and one CPU thread. Dependency versions and seed are recorded. See [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW) and [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CrossEntropyLoss.html).

Two logistic regression baselines use the same normalized features/splits, C=1, lbfgs and max_iter=2000. Their coefficient/intercept counts are 155 and 1,565. Neural selection is strictly between NN1 and NN2 by validation macro F1, even if a logistic baseline performs better; the complete comparison remains visible. Ties favor NN1 by stable ordering.

The rule baseline uses actual recorded events, the controller's default movement mapping, duration/margin/quality/blink requirements and abstention behavior. It does not invent a Frustrated or Neutral mapping. Legacy squint→Uncertain is outside the classifier vocabulary and abstains. Chat-specific typing/cooldown context is unavailable in posed trials; this limitation is recorded. Its latency measures event-to-label logic, while neural/logistic latency measures already-extracted vector inference; neither is end-to-end camera latency.

The selected neural model's rejection policy is fitted on validation only: confidence thresholds [0,.3,.4,.5,.6,.7,.8] and top-two margins [0,.05,.1,.2], maximizing macro F1 with abstentions counted as errors. Ties prefer more abstention. This does not calibrate softmax probabilities into probabilities of true emotion. Freeze selection/policy before reporting test results. Neutral predictions do not prompt in the live UI, even though Neutral remains a valid evaluated class.

Results include accuracy, macro/per-class precision/recall/F1, confusion matrices with an abstention column, coverage, abstention, training/validation loss and accuracy histories, checkpoint epoch, parameter counts and CPU inference timing. Figures include loss/accuracy curves, both neural confusion matrices, per-emotion F1, method comparison, representative signals, baseline subtraction and latency. Learning curves use balanced subsets of 10/20/30/40 training trials per class for a complete dataset, fixed validation rows, and freshly fitted subset-only standardization; test data are not used for these curves.

## Live integration and domain shift

### Figure 6: Event-triggered live interpretation

```mermaid
flowchart TD
  MediaPipe[Existing continuous MediaPipe detector] --> Gate[Calibrated movement event]
  Gate --> Choice[Inference selector]
  Choice --> Rules[Existing rule-based mapping]
  Choice --> Temporal[Past event-relative score history]
  Temporal --> NN[Loaded local JavaScript neural model]
  NN --> Abstain[Neutral / uncertain / insufficient evidence: no prompt]
  NN --> Confirm[Emotion hypothesis: Yes / No]
  Rules --> Confirm
  Confirm --> Yes[Yes: confirmed self-report]
  Confirm --> No[No: rejection, no alternative label]
  Yes --> Controller[Existing mode and interruption safeguards]
  Controller --> Ollama[Local Ollama text-only instruction]
  No --> Feedback[Separate natural-feedback export]
  Future[Future OpenFace provider with its own inputs] -.-> Choice
```

`inferEvent` waits for at least 1.7 seconds of observed event history, then uses up to one second before onset and up to two seconds after onset, capped at the latest observed timestamp. It never requires a future offset. The stable interval begins at detected onset; feature coverage requirements still apply. It filters to the event's profile/version and abstains if evidence is incomplete. Short events may produce no learned classification. This adds temporal evidence latency beyond the original rule prompt.

Controlled trials use known 2–4 s hold boundaries and a full five seconds. Live events have detector-dependent onset, shorter pre/post history, unknown cue/intensity and no known future relaxation. These are substantive domain differences. `event_relative_test` separately evaluates causal windows from recorded events, counting missing windows as abstentions; it remains a posed-data simulation, not natural generalization evidence.

The browser validates feature ordering, dimensions, class encoding, configuration and numeric weights, then evaluates Linear/ReLU layers and stable softmax in JavaScript. Dropout is absent at inference. Both trained exports are checked against Python checkpoint predictions at tolerance 1e-5. No inference server is required.

Learned predictions always require confirmation before adaptation, including if the old expression-only experimental checkbox is enabled. Rejections cannot cancel or restart LLM generation. Thinking-only and final-answer-phase interruption still use the existing controller. Natural confirmed, rejected and manual feedback retains scores and provenance separately from posed trials; rejection is not a label for another class. Adaptive thresholds change event sensitivity only and never automatically retrain neural weights.

A future OpenFace provider can implement a separate event-to-prediction adapter. It would require its own image/landmark inputs, supported-class mapping, privacy controls and validation. It cannot be assumed to consume MediaPipe vectors or supply these five classes. The current implementation is fully MediaPipe-only.

## Storage, commands and limitations

See [Emotion classifier workflow](../EMOTION_CLASSIFIER.md) for exact commands, directories and manual tests. Original browser JSON downloads are the reproducible source. Processed arrays, metadata and CSV features are separate from raw recordings. Checkpoints, export weights, numerical metrics and figures are separate results artifacts. Synthetic smoke artifacts are explicitly marked and stored under `training/synthetic-test/`, not the participant results directory.

Automated tests cover state transitions, balanced counts, native statistics, raw scores, phase timing, export/resume, feature definitions, split separation, standardization, deterministic training, exports, numerical agreement, abstention, mandatory confirmation and existing regression behavior. Actual webcam operation and a 300-trial participant session have not been performed for this change.

Statistical limitations: single-participant posed cues, correlated repeated trials, fixed block order, possible fatigue/intensity drift, limited validation/test sizes (10/class), heuristic event onset, provisional calibration, confidence selected on only 50 validation trials, and substantial posed-to-natural domain shift. No representation is claimed superior on participant data. A trained model should be treated as an experimental mapping from facial movements to cue labels, not a measurement of genuine emotion.


## Files and verification recorded for this implementation

| Area | Files |
|---|---|
| Contract and collection | `emotion/schema.json`, `schema.mjs`, `collection.mjs`, `ui.mjs` |
| Browser classifier | `emotion/inference.mjs`, `parity.mjs` |
| Shared tracker/calibration | `multi-expression/detection.mjs`, `dashboard.mjs`, `guided-ui.mjs`, `adaptive.mjs` |
| Tabs and LLM integration | `Unspoken_Calibration_Experiment.html`, `llm/controller.mjs`, `llm/ui.mjs` |
| Python pipeline | `training/features.py`, `preprocess.py`, `train.py`, `verify_export.py`, `requirements.txt` |
| Rule baseline and synthetic verification | `training/rule-baseline.mjs`, `synthetic-fixture.mjs`, `test_pipeline.py` |
| JavaScript/browser tests | `tests/emotion-collection.test.mjs`, `emotion-inference.test.mjs`, `tests/browser/harness.html` |
| Documentation | `README.md`, `LLM_SETUP.md`, `docs/EMOTION_CLASSIFIER.md`, this ADR, `docs/figures/`, `training/docs_figures.py` |

Verification: 99 JavaScript unit tests, 64 browser checks, and seven Python tests passed. The full 300-trial synthetic smoke run completed preprocessing, both neural networks, both logistic baselines, recorded-event rule evaluation, learning curves and 12 result figures. Both checkpoint-to-JavaScript checks passed: maximum probability differences approximately 1.57e-8 (engineered) and 1.02e-7 (native), below the 1e-5 tolerance. These results validate software execution only. No real webcam trial, participant dataset or participant-trained classifier was produced.

## Supplemental retrospective calibration extension

See [supplemental calibration instructions](../SUPPLEMENTAL_CALIBRATION.md) for current implementation scope and commands. Additional signals are `(mouthFrownLeft+mouthFrownRight)/2`, `(mouthPressLeft+mouthPressRight)/2`, and `(eyeWideLeft+eyeWideRight)/2`. Guided neutral/trial timing and F1 threshold selection are reused. Angle 2 is collected first but explicitly assigned blocks 4–6; Angle 1 is assigned blocks 1–3. Source profiles and original labels are retained. Original neutral recordings supply new-signal baselines when complete; otherwise the verification report identifies supplemental baseline fallback. Approximate camera reconstruction is a retrospective limitation, not equivalent to contemporaneous calibration.

```mermaid
flowchart LR
  Original[Original six-block dataset] --> Enrich[Retrospective signal extraction and temporal replay]
  A2[Angle 2 supplemental profile: blocks 4–6] --> Enrich
  A1[Angle 1 supplemental profile: blocks 1–3] --> Enrich
  Enrich --> Dataset[Separate enriched JSON: original labels preserved]
  Enrich --> Report[Verification report and baseline fallbacks]
  Report --> Review[User review required]
  Dataset --> Features[48 engineered features / 312 native features]
  Review --> Features
```

Updated NN1 architecture is 48→16→8→5 (965 parameters). NN2 and block partitions are unchanged. No participant training has been started. Main-dashboard/adaptive integration and live 48-feature inference remain outstanding; the supplemental recorder and retrospective processing are a staged implementation.

## Addendum: representation ablation, deployment and margin correction

Decision: compare engineered (48), native (312) and combined (360) temporal-feature networks under identical hyperparameters and five seeds; select the architecture by mean validation macro F1 and the deployment checkpoint by validation macro F1 only. Result: native (`nn_native_seed22`). Bundled models are exposed in the LLM tab next to the preserved rule-based baseline; confirmation before reprompting is unchanged. The expression-specific uncertainty margin `min(0.01, 0.1 x threshold)` replaces the fixed 0.01 for live and retrospective detection (the fixed margin made negative frowning detections impossible at a 0.01 threshold). Consequences, numbers and limitations (single participant, posed cues, camera-angle confound, live/training window mismatch): see [../ABLATION_RESULTS.md](../ABLATION_RESULTS.md).
