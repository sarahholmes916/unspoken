# Supplemental calibration: collect without repeating emotion trials

The supplemental recorder and retrospective enrichment command are available. The three additions are **frowning**, **lip pressing**, and **eye widening**, each the mean of its left/right native MediaPipe channels. Original five expression equations, original profiles and emotion labels are preserved.

## Collect Camera Angle 2 first

1. Start `python serve.py` inside `Unspoken`, open the app and Ctrl+F5.
2. Start the existing shared webcam and open **Emotion Training Data Collection**. You do not need to start another emotion collection session or import the original dataset to record supplemental calibration.
3. Find **Supplemental Expression Calibration** below the collection controls.
4. Leave **Camera Angle 2 — blocks 4, 5, 6 — collect first** selected.
5. Click **Record neutral + three expressions**. Follow the fresh neutral baseline and three rounds of guided frowning, lip pressing and eye widening.
6. Review each expression's baseline, threshold and quality. Click **Accept** for each usable result; **Repeat** records a fresh neutral baseline and only that expression. Other accepted expressions are retained.
7. Click **Export supplemental profile**. Keep the downloaded `supplement-angle2-….json` file.

## Collect Camera Angle 1 second

Reposition yourself and the camera to approximate the first configuration. Select **Camera Angle 1 — blocks 1, 2, 3 — collect second** and repeat the steps above. Export its separate `supplement-angle1-….json`. The selector and saved block IDs determine association; collection order does not. The heading stays visible during recording.

Each profile includes raw calibration frames, all 52 channels, three continuous scores, neutral statistics, guided-trial statistics, thresholds, quality, settings, timestamps and explicit angle/block association. Smoothed scores are explicitly null because the existing multi-expression detector uses raw scores plus temporal persistence. No new numerical smoother is invented. Neither profile overwrites your original calibration or recordings.

## Enrich the original dataset

Run from `Unspoken`, replacing all placeholder paths:

```powershell
node training/retrospective.mjs "C:\data\original.json" "C:\data\angle1.json" "C:\data\angle2.json" "C:\data\enriched.json" "C:\data\verification.json"
```

Input profile order does not control block assignment. Both angle IDs must be present, accepted and associated with the prescribed blocks. Outputs must differ from inputs. The enriched JSON adds `retrospective` and per-trial/per-frame `supplemental` fields while retaining original five-channel fields and labels unchanged.

The command recomputes signals from saved native channels and replays the existing persistence tracker with the new thresholds and uncertainty band. It records retrospective event onset/offset, thresholds, nullable detection states and angle/profile IDs. Baselines for feature normalization preferentially come from the trial's original neutral recordings; every fallback to supplemental neutral statistics is listed in verification. No emotion labels optimize thresholds or change assignments.

Review `verification.json`: accepted count (expected 300), emotion/block counts, angle assignments, original profile IDs, thresholds, detection counts, missing frames and neutral-baseline fallbacks. Camera reproduction is approximate and all new detections are explicitly retrospective.

Only **after reviewing the summary**, preprocess with:

```powershell
python training/preprocess.py "C:\data\enriched.json" --out training/processed-supplemental --reviewed-supplemental
```

This produces 48 engineered features (eight signals × six statistics) and the unchanged 312 native features. NN1 becomes 48→16→8→5, with 965 parameters; NN2 remains 312→16→8→5. Block partitions remain 1–4 training, 5 validation, 6 testing. Do not start participant training until both real profiles and the verification review are complete.

## Current integration boundary

The new signals are available in the supplemental live plots, guided calibration, profile export/import and retrospective preprocessing. Integration into the main eight-expression dashboard, adaptive optimization/manual localization, and live 48-feature inference is not yet complete. The existing five-expression application remains operational. Do not treat this as completion of those remaining integration requirements.

## Uncertainty margin correction

Detection uses `min(0.01, 0.1 x personalized threshold)` as the indeterminate half-width instead of a fixed 0.01 (`uncertaintyMarginFor`). Corrected retrospective labels were written to `Unspoken_Data/enriched-margin-v2.json`; `enriched.json` is unchanged. Validation on guided recordings and before/after counts: [ABLATION_RESULTS.md section 6](ABLATION_RESULTS.md).
