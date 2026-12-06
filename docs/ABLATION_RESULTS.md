# Facial-feature representation ablation: methods, results and limitations

Single participant, six recording blocks, five deliberately performed, cue-labeled emotion classes. These results do **not** show recognition of genuine or spontaneous emotion.

## 1. Dataset collection and calibration

- 300 accepted trials (60 per class; 50 per block), about 5 s each, 89,961 accepted frames. Eleven rejected attempts (wrong expression, paused or stopped partial trials) are excluded from every fit, standardization, validation, test and learning curve. Source: `Unspoken_Data/enriched.json` (SHA-256 `e092c558…c73f2`, unchanged).
- Protocol per trial: 0-1 s neutral, 1-2 s transition, 2-4 s hold, 4-5 s relaxation.
- Blocks 1-3 were recorded at Camera Angle 1, blocks 4-6 at Camera Angle 2. Each angle has its own original personalized neutral calibration (never one profile for all trials).
- Channels: 52 native MediaPipe blendshapes plus 8 engineered signals: brow furrow, brow raise, smile, squint, mouth opening (`expression_scores`) and frowning, lip pressing, eye widening (`supplemental.raw_scores`, collected retrospectively with supplemental guided calibration, Angle 2 first, then Angle 1). Supplemental neutral statistics come from each trial's original calibration recordings (`source: original_trial_calibration_recordings`).
- The enriched file lists five channels in `schema.engineered` and eight in `retrospective.engineered_channels`; `training/preprocess.py` reads the latter and asserts the exact order.

## 2. Temporal features (`training/features.py`, mirrored in `emotion/inference.mjs`)

Six statistics per channel: mean, max, std (2-4 s hold); mean change from the trial's neutral baseline (hold); seconds above `neutral mean + 3 x max(neutral std, 0.01)` (whole trial); maximum smoothed onset velocity (100 ms causal moving average, up to the end of the hold; timestamps in ms, velocity per second). The pre-hold transition frames feed the onset features.

The live pipeline stored no smoothed scores, so smoothing is **applied retrospectively** during preprocessing with the same 100 ms window the live code uses.

Dimensions asserted before training (`training/ablation.py::check_data`): engineered (300, 48), native (300, 312), combined (300, 360) = engineered then native, unchanged order, same trial IDs and labels, all finite. Standardization is fitted on the 200 training trials only.

## 3. Models and protocol

| Model | Architecture | Parameters |
|---|---|---:|
| NN 1 engineered | 48 -> 16 -> 8 -> 5 | 965 |
| NN 2 native | 312 -> 16 -> 8 -> 5 | 5,189 |
| NN 3 combined | 360 -> 16 -> 8 -> 5 | 5,957 |

Identical for all: ReLU, dropout 0.2, AdamW (lr 0.001, **weight decay 0.01 = AdamW default; not in the original spec, documented deviation**), batch 16, max 100 epochs, early stopping patience 10 on validation macro F1, cross-entropy. Partition by block: train 1-4 (200), validation 5 (50), test 6 (50). Seeds 11, 22, 33, 44, 55. Logistic regression (C=1, lbfgs) baselines for all three representations; the existing rule-based baseline is evaluated on the same trials.

Selection (fixed before the test block was evaluated): architecture = highest mean validation macro F1 over five seeds; deployment checkpoint = best validation macro F1 within the architecture (ties: first seed). The abstention policy is fitted on validation only.

The engineered signals are deterministic functions of the native blendshapes. The combined vector is a redundant alternative representation, not new information; whether it helps is an empirical question.

## 4. Results (CPU run, `training/ablation-results/`)

Mean +/- sample SD over five seeds; seeds vary initialization/batch order only, on the same 50 test trials (they are **not** five independent participants).

| Method | Val macro F1 | Test accuracy | Test macro F1 | Parameters | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| NN engineered | 0.806 +/- 0.053 | 0.824 +/- 0.052 | 0.823 +/- 0.054 | 965 | 0.032 |
| LogReg engineered | 0.749 | 0.720 | 0.712 | 245 | 0.039 |
| **NN native** | **0.964 +/- 0.017** | **0.932 +/- 0.039** | **0.933 +/- 0.039** | 5,189 | 0.032 |
| LogReg native | 0.960 | 0.800 | 0.796 | 1,565 | 0.040 |
| NN combined | 0.903 +/- 0.130 | 0.884 +/- 0.071 | 0.872 +/- 0.096 | 5,957 | 0.032 |
| LogReg combined | 0.960 | 0.820 | 0.815 | 1,805 | 0.040 |
| Rule-based | 0.304 (coverage 26%) | 0.200 (coverage 22%) | 0.258 | 0 | 0.002 |

Latency is the classifier only (median of 100 single-trial calls), excluding feature extraction and the face-landmark detector.

**Rule-based baseline abstains** on 37/50 validation and 39/50 test trials. Counting abstentions as errors it scores 0.26/0.20 accuracy; on the trials it answered, accuracy is 13/13 (validation) and 10/11 (test). Coverage and conditional accuracy are reported separately in `rule_based_coverage.json`.

**Selected:** NN native (best mean validation macro F1; combined's mean was pulled down by one seed that early-stopped at epoch 9 with validation macro F1 0.672). Deployment checkpoint `nn_native_seed22` (epoch 14): validation macro F1 0.980, test accuracy 0.96 / macro F1 0.960 (one Pleased->Surprised and one Frustrated->Confused error). Selecting this single best seed is optimistic; the five-seed mean (test macro F1 0.933) is the honest expectation.

Secondary, post-hoc (`ablation-results/event_relative_check.json`): live-style causal event-relative windows exist for only 8/50 validation and 10/50 test trials (those with a recorded expression event); the deployed models classify 9-10 of 10 correctly, which is far too few trials to support a conclusion.

Figures (PNG and SVG), CSV and JSON: `training/ablation-results/figures/`, `model_comparison.csv`, `per_seed_metrics.csv`, `per_class_metrics.csv`, `learning_curves.csv`, `summary.json`, `results.json`.

## 5. Live integration

`llm/ui.mjs` offers: rule-based (default), engineered NN, native NN, combined NN, and a custom model loaded from file. Bundled models live in `emotion/models/` (`manifest.json`, `nn_*.json`, parity fixtures); they are exported from validation-selected checkpoints by `training/export_models.py`. JavaScript reproduces PyTorch probabilities to within 1e-7, and its features match Python on real recorded trials to 1e-15 (48/312/360 features).

The panel shows the classifier, predicted emotion, uncalibrated softmax confidence (not a probability) and latency (features + network). A prediction only creates a pending offer; the user's confirmation is still required before the LLM is reprompted. Adaptive calibration, streaming, interruption and feedback are unchanged.

Live inference waits until 1.7 s of history after an event onset, then uses frames from onset-1 s to onset+2 s (never future frames). **Mismatches:** training windows use fixed 2-4 s hold boundaries from a prompted protocol, live windows are event-relative; live neutral statistics for the three supplemental signals are derived from the live native calibration (mean exact; std is an upper bound, which cannot change the features because the 0.01 std floor dominates in the recorded data); live latency includes feature extraction.

## 6. Uncertainty-margin correction (retrospective detection labels)

The binary detection counts were verified on accepted frames (`training/detection-counts.json`): frowning True 4,962 / False 0 / null 84,999; lip pressing 5,030 / 83,466 / 1,465; eye widening 2,170 / 85,636 / 2,155. Every null lay inside the fixed margin of 0.01; with a 0.01 frowning threshold this made all scores 0-0.02 indeterminate, so a negative was impossible. This was a configuration artifact, not a data defect.

Fix: margin = min(0.01, 0.1 x personalized threshold) (`uncertaintyMarginFor`, `multi-expression/config.mjs`), used by live `detectExpressions` and by `training/retrospective.mjs`. Validated on the guided calibration recordings only (`training/margin-validation.json`): for frowning the number of determinate negatives goes from 0 to all 1,319 (Angle 1) / 2,638 (Angle 2), with determinate sensitivity 0.67 / 0.78; thresholds >= 0.1 are unchanged. The corrected labels are in the new `Unspoken_Data/enriched-margin-v2.json`; `enriched.json` is preserved. Accepted-frame counts after the correction: frowning 11,400 / 75,627 / 2,934; lip pressing 5,108 / 84,366 / 487; eye widening 2,325 / 86,560 / 1,076. The neural networks use continuous scores only, so training results are unaffected. Remaining nulls are scores genuinely near a threshold or invalid frames. The 0.1 fraction was not tuned; it remains a heuristic.

## 7. Limitations

- One participant; posed cues, not spontaneous emotion; labels are cues, not verified internal states.
- Only 200 training trials; larger inputs (312/360) can overfit, and seed variance is large (combined).
- Camera angle is confounded with block; validation and test (Angle 2) share an angle with training block 4, so cross-angle or cross-day generalization is untested. Retrospective camera reproduction is approximate.
- Retrospective calibration and retrospective smoothing are approximations of what the live pipeline would have stored.
- Combined features are redundant by construction.
- Controlled five-second recordings differ from live LLM interactions (attention, typing, spontaneous movement); the rule-based baseline's low scores partly reflect that its mapping was not designed for these five classes.
- Test results come from one 50-trial block; differences of a few trials are not significant.
