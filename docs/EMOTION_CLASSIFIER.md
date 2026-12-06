# Emotion classifier: recording, training and live use

All commands below run in PowerShell from:

```powershell
cd C:\Users\sarah\Downloads\Unspoken_Full_Project\Unspoken
```

## 1. Record your dataset

```powershell
python serve.py
```

Open http://localhost:8000/Unspoken_Calibration_Experiment.html and Ctrl+F5. Start the shared webcam. In part **6b**, choose **Start guided calibration**: neutral recording followed by deliberate expression trials. Review the profile, neutral statistics and thresholds. Old profiles without all 52 channel statistics or original recordings need a fresh guided calibration.

Open **Emotion Training Data Collection**. Set a participant ID and seed; leave block breaks enabled initially. Review the calibration details and click **Start recording**. Follow the neutral → transition → hold → relax phases. Vary reaction intensity and facial movements naturally. Neutral may include ordinary blinking/reading. The full target is six blocks of 50 accepted trials, balanced at 10 per emotion per block.

At each block break, **Export complete session JSON**. Downloads go to your browser's download destination; choose a memorable filename. These are complete cumulative exports, not six files that must be concatenated. Keep the latest complete export. The page keeps data only in memory. CSV is useful for analysis but JSON is required for resume/preprocessing because it includes calibration recordings.

Pause or Stop at any time. Partial attempts are rejected and repeated on resume. **Reject and repeat previous trial** removes that attempt from accepted counts without erasing its recording. Invalid tracking trials are retried automatically. Moving to another tab or hiding the page pauses collection to avoid unseen cues. Review trials and native channels below the controls.

To resume after reload, start the webcam, open the collection tab, import your cumulative JSON and choose **Resume / next block**. It uses the saved calibration bundle. At block breaks you may return to part 6b and recalibrate; the next block stores a new calibration association. A paused partial block continues with its saved calibration.

No webcam images or video are saved by collection. No training data goes to Ollama or a cloud service.

## 2. Install/check Python dependencies

The current machine already had these libraries available. On another environment:

```powershell
python -m pip install -r training/requirements.txt
```

CPU training is the default. Dependencies are NumPy, PyTorch, scikit-learn and Matplotlib. Actual versions and seeds are recorded in results.

## 3. Preprocess the complete JSON export

Replace the input path with your actual browser download:

```powershell
python training/preprocess.py "C:\Users\sarah\Downloads\YOUR_SESSION.json" --out training/processed
```

This requires the complete balanced 300 accepted trials after quality validation. It preserves the input JSON and writes:

- `training/processed/data.npz`: raw and standardized 300×30/300×312 features, labels, blocks, partition indices and event-relative features.
- `training/processed/metadata.json`: schema, source SHA-256, trial IDs, split definitions, feature order and training-only normalizers.
- `training/processed/engineered_features.csv` and `native_features.csv`: unstandardized feature vectors with identifiers.

The stable interval is 2–4 seconds; full recordings remain available for duration/onset analysis. Block split is 1–4 training, 5 validation, 6 testing. See [ADR 002](adr/002-emotion-training-classifier.md) for exact equations and data-quality requirements.

## 4. Train and evaluate

```powershell
python training/train.py --processed training/processed --out training/results --seed 42 --epochs 100
python training/verify_export.py training/results
```

The training command trains both neural networks and both logistic baselines, selects a neural network using validation macro F1, evaluates all methods on the held-out trials, and produces learning curves. Test data never select weights, normalizers or abstention thresholds.

Outputs in `training/results/`:

- `nn_engineered.pt`, `nn_native.pt`: best validation checkpoints (677 and 5,189 parameters).
- `lr_engineered.json`, `lr_native.json`: logistic coefficients and normalizers.
- `selection.json`: frozen neural selection and validation-based abstention policy.
- `results.json`: configuration, versions, histories, metrics, confusion matrices, learning curves and dataset provenance.
- `selected-model.json`: model selected for browser use; complete weights, normalization and extraction contract.
- `nn_engineered-model.json`, `nn_native-model.json`: both browser-compatible neural exports.
- `parity.json`, `nn_engineered-parity.json`, `nn_native-parity.json`: Python numerical reference fixtures.
- `figures/`: PNG loss/accuracy curves, neural confusion matrices, per-emotion performance, comparison, latency, learning curves, representative signals and baseline-subtraction plot.

Rerunning with the same output directory replaces generated artifacts there. Use a new `--out` directory to retain another experimental run. Do not report synthetic software-test plots as participant results.

## 5. Enable learned inference

Start Ollama and open **LLM Interaction**. Use **Load trained model** to select your `training/results/selected-model.json`, then choose **Learned neural network inference**. Keep a valid calibrated profile active. No extra server is needed.

Meaningful movements still come from the existing personalized/adaptive detector. The classifier waits for adequate past movement history, interprets the event, and either abstains or asks an emotion question. Neutral does not normally prompt. Yes permits adaptation under the selected mode; No leaves the LLM stream running. Rule-based inference remains selectable. Adaptive calibration does not retrain the classifier.

Natural feedback exports remain separate from posed training data. The model is a controlled proof of concept, not proof of genuine-emotion recognition. Short movements and insufficient history may abstain; live feature windows differ from posed trial windows.

## 6. Tests

```powershell
npm.cmd test
npm.cmd run test:browser
python -m unittest discover -s training -p test_pipeline.py -v
```

Optional complete **synthetic software smoke test**:

```powershell
node training/synthetic-fixture.mjs training/synthetic-test/dataset.json
python training/preprocess.py training/synthetic-test/dataset.json --out training/synthetic-test/processed
python training/train.py --processed training/synthetic-test/processed --out training/synthetic-test/results --epochs 100
python training/verify_export.py training/synthetic-test/results
```

All files under `training/synthetic-test/` are fabricated test fixtures/artifacts, clearly labeled synthetic. They verify execution and numerical agreement, not classification performance on people. Documentation-only illustrations can be regenerated with `python training/docs_figures.py`.

Manual acceptance: perform fresh guided calibration, record/reject/pause/resume a few trials, export/import, and check exact accepted counts and signal plots. Verify camera moves between all three tabs. After actual collection/training, load the selected model, compare rule/learned behavior, test Yes/No while thinking and while answering, and verify adaptive threshold updates leave network weights unchanged. No real webcam trial has been claimed by automated verification.
