# Facial feature representation ablation

Feature representation ablation; engineered signals are derived from native blendshapes, not independent raw information.

Selected architecture: **nn_native**. Checkpoint: **nn_native_seed22**, epoch 14.

Architecture selected by mean validation macro F1; checkpoint selected by its validation macro F1. Test scores did not select either.

300 accepted trials; all 11 rejected attempts excluded. Blocks 1–4: 200 training; block 5: 50 validation; block 6: 50 test. Seeds: 11, 22, 33, 44, 55.

| Method | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| nn_engineered | 0.8056 ± 0.0530 | 0.8240 ± 0.0518 | 0.8506 ± 0.0569 | 0.8240 ± 0.0518 | 0.8227 ± 0.0540 | 965 |
| lr_engineered | 0.7485 ± 0.0000 | 0.7200 ± 0.0000 | 0.7752 ± 0.0000 | 0.7200 ± 0.0000 | 0.7118 ± 0.0000 | 245 |
| nn_native | 0.9638 ± 0.0168 | 0.9320 ± 0.0390 | 0.9438 ± 0.0315 | 0.9320 ± 0.0390 | 0.9325 ± 0.0386 | 5189 |
| lr_native | 0.9599 ± 0.0000 | 0.8000 ± 0.0000 | 0.8319 ± 0.0000 | 0.8000 ± 0.0000 | 0.7964 ± 0.0000 | 1565 |
| nn_combined | 0.9028 ± 0.1298 | 0.8840 ± 0.0713 | 0.8799 ± 0.1067 | 0.8840 ± 0.0713 | 0.8724 ± 0.0958 | 5957 |
| lr_combined | 0.9599 ± 0.0000 | 0.8200 ± 0.0000 | 0.8510 ± 0.0000 | 0.8200 ± 0.0000 | 0.8154 ± 0.0000 | 1805 |
| rule_based | 0.3038 ± 0.0000 | 0.2000 ± 0.0000 | 0.3667 ± 0.0000 | 0.2000 ± 0.0000 | 0.2583 ± 0.0000 | 0 |

SD uses ddof=1 across seeds. Rule-based baseline is a single fixed method; its SD is shown as zero, not estimated from independent runs.

## Interpretation

- Single participant, posed cues; not genuine emotion recognition.
- Five seeds reuse the same 50 held-out trials; seed SD is optimization variation, not participant uncertainty.
- Combined features contain deterministic redundancy; larger input layer can overfit 200 training trials.
- Camera angle is confounded with block/time; retrospective camera reproduction is approximate.
- Rule latency excludes detector cost; learned latency excludes temporal extraction.
- Logistic lbfgs is effectively deterministic; repeated seeds may give zero SD.

Engineered channels summarize bilateral/weighted facial movements already present in the native channels. Their temporal statistics provide a different inductive bias, not new independent sensor data. Concatenation can help optimization or duplicate correlated predictors; performance must be measured, not assumed.

See figures/ for confusion matrices (mean seed counts, not 250 independent trials), per-class comparisons, all-seed training traces, learning curves, latency and parameter counts.

The selected JSON/checkpoint are offline artifacts; browser support for the extended 48/360-feature representations is a separate integration step.