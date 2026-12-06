# Local LLM Interaction

The existing calibration page now has two tabs: **Calibration, detection & feedback** and **LLM Interaction**. Both use the same webcam element, MediaPipe tracker, thresholds, and in-memory calibration profiles. Chat works without camera permission. Change threshold mode in part 8 and calibrate in part 6 before switching to chat.

## Launch on Windows

Ollama is already installed on this machine, with `gpt-oss:20b` available. No new models were downloaded. For another machine, install Ollama from https://ollama.com/download/windows and Python from https://www.python.org/downloads/windows/ first. No Python packages or npm dependencies are needed to run this app.

Open Ollama from the Start menu. If its background service is not running, use a separate PowerShell terminal:

```powershell
ollama serve
```

If this reports that port 11434 is already in use, Ollama is likely already running. Check:

```powershell
ollama list
```

Stop the previous Python web server with Ctrl+C, then run:

```powershell
cd C:\Users\sarah\Downloads\Unspoken_Full_Project\Unspoken
python serve.py
```

If `python` is unavailable, use `py serve.py`. Open http://localhost:8000/Unspoken_Calibration_Experiment.html and select **LLM Interaction**. Use Ctrl+F5 once after upgrading the application. This server binds only to loopback and disables asset caching. The old `python -m http.server` command also works; the new launcher avoids stale modules.

## Optional model installation

Run only the downloads you want; models are large and use local RAM/GPU memory. `gpt-oss:20b` is already installed here.

```powershell
ollama pull deepseek-r1:8b
ollama pull qwen3:8b
ollama pull gpt-oss:20b
```

Click **Check installed models**, then select a model. Missing models display their installation command and disable Send. Nothing downloads automatically. Thinking is requested with `true` for DeepSeek/Qwen and the selected Thinking level (Low, Medium, or High; default High) for GPT-OSS, and appears only if Ollama emits a separate `message.thinking` field. Use an up-to-date Ollama version.

If the browser cannot reach Ollama, check `ollama list` and http://localhost:11434/api/tags. If cross-origin access is rejected, quit the Ollama tray application and start it in PowerShell with:

```powershell
$env:OLLAMA_ORIGINS = "http://localhost:8000,http://127.0.0.1:8000"
ollama serve
```

Keep the page and Ollama local. Do not expose either server publicly.

## Test the three modes

1. **A · No adaptation:** Send a question. Watch thinking and answer separately. Simulate a sustained event using the testing panel; answer the emotion question; confirmation is recorded without adaptation. Try a follow-up question and Stop generation.
2. **B · Post-response adaptation:** Select the mode before sending. Wait for completion, then simulate a brow furrow within the default 15-second window. Answer the emotion question with **Yes** or **No**. The original and revised outputs remain available for comparison.
3. **C · Mid-response adaptation:** Ask for a long explanation. After the first non-empty streamed thinking or final-answer chunk, simulate a brow furrow. By default, answer the emotion question with **Yes**. The original HTTP generation is aborted and its partial output becomes expandable; a fresh request answers the original question using completed conversation history and an explicit partial-answer reference. Old tokens cannot enter the new response. To test automatic interruption, explicitly check the experimental option before triggering an event. A thinking-only chunk qualifies: the controller does not wait for final-answer text. Empty chunks do not qualify. All other safeguards and confirmation settings still apply. Only one adaptation per question is allowed.

Simulation waits the configured sustained duration, uses a new onset timestamp, and labels the interaction synthetic. Synthetic turns are excluded from the comparison dashboard. For real detections, start the shared webcam and hold the expression beyond the configured duration. No model output is needed to operate the calibration tab.

Mappings can be disabled or edited. All default mappings ask for emotion confirmation, including smile and mouth opening. Default safeguards: 500 ms duration, 0.05 score margin, 20-second cooldown, no typing in the preceding 1.5 seconds, no initialization interruption, no blink overlap, and no events that began before generation. The margin is a heuristic, not a probability. **Disable facial adaptation** immediately prevents future adaptations; **Stop generation** cancels the current HTTP stream.

## Records and interpretation

Exports include model, prompt, initial mode/settings, calibration profile ID/name and thresholds, generation start/first token/end times, original/adapted answer and thinking text, detected high-level events, decisions, cancellation/restart dispatch time, completed-response latency, and optional unnecessary-adaptation ratings. CSV has JSON-valued cells for generation/event arrays. Timestamps are Unix milliseconds. Cancel/restart measures client-side cancellation to new-request dispatch, not GPU teardown; first-token times measure model startup separately.

Only high-level facial instructions and text conversation context go to localhost Ollama. No webcam frames, images, or raw blendshapes are sent. The previous event-review snapshots remain in tab memory only, capped at 200 and excluded from all exports. No images/video are persisted. Chat and evaluation records also remain in memory until explicitly exported. Reloading clears the session.

The comparison shows session counts, adaptation counts, user-rated unnecessary adaptations, and mean total latency for completed turns. These are observational measurements, not emotion recognition accuracy or a controlled causal comparison. Mode/settings should be kept fixed within an interaction. Manual reviews do not retrain thresholds or establish emotions.

## Verification

```powershell
cd C:\Users\sarah\Downloads\Unspoken_Full_Project\Unspoken
npm.cmd test
npm.cmd run test:browser
node tests/live-ollama.mjs
```

Node is needed only for tests. Browser tests use installed Chrome/Edge and synthetic frames. The opt-in live smoke test runs the already-installed `gpt-oss:20b`, checks answer/thinking streaming, and aborts a second HTTP request after its first token. It never downloads models.

Verification before adaptive changes: 73 unit tests, 45 browser checks, and live GPT-OSS answer/thinking streaming and HTTP cancellation. Real webcam-triggered interruption and the other two model weights have not been tested. Cancellation closes the HTTP request; server-side compute teardown timing depends on Ollama and is not instrumented. First-model loading can be slow. This app streams text without Markdown rendering, tools, or persistent chat storage.

Implementation: `llm/controller.mjs` owns history, interruption state and safeguards; `llm/ollama.mjs` owns direct HTTP streaming; `llm/ui.mjs` and `ui.css` add the tab; `multi-expression/dashboard.mjs` exposes a high-level view of existing tracking; `Unspoken_Calibration_Experiment.html` mounts both interfaces. `serve.py` is a local static launcher. Tests are in `tests/llm.test.mjs`, the extended browser harness, and `tests/live-ollama.mjs`.

API references: https://docs.ollama.com/api/chat, https://docs.ollama.com/api/tags, https://docs.ollama.com/capabilities/thinking, https://docs.ollama.com/faq.

## Adaptive emotion workflow

See [ADR 001](docs/adr/001-adaptive-emotion-calibration.md) for the implementation specification and pipeline figures. Emotion confirmations now use **Yes / No**. Yes records a confirmed self-report before applying the selected mode's safeguards. No records an emotion-inference error without cancelling or reprompting. No-adaptation mode records confirmations; smile and mouth opening now offer configurable emotion questions. Unanswered questions provide no training label.

The right-hand feedback panel supports manual emotions, optional detailed corrections and recalibration review. A 10-second score buffer uses the existing tracker. Adaptive updates need three distinct usable feedback events per expression, both positive and negative evidence, and improved weighted temporal-replay loss. Review/apply is mandatory. The experimental automatic-interruption checkbox is a separate expression-only workflow and remains off by default. Recalibration never interrupts an active LLM request.

Interaction exports include the adaptive audit, examples and profile versions. Subsequent part-8 recordings compare fixed, initial personalized and adaptive predictions separately from training feedback. See the ADR for configurable defaults and limitations; actual webcam validation is still pending.


## Learned emotion interpretation

The third **Emotion Training Data Collection** tab and local Python training pipeline are documented in [Emotion classifier workflow](docs/EMOTION_CLASSIFIER.md) and [ADR 002](docs/adr/002-emotion-training-classifier.md). After participant training, import `selected-model.json` using **Load trained model**, then choose **Learned neural network inference**. Without an imported valid model the learned option stays disabled. The original detector still controls movement events; Neutral, ambiguous and insufficient-history results do not prompt. Learned predictions always require confirmation, including when the separate expression-only experiment is enabled. A No response never interrupts generation. Natural feedback is exported separately from posed training data.

## Timing fixes and display experiment

See [ADR 004](docs/adr/004-controller-timing.md) for the full pipeline and measurements. A first **thinking** token qualifies for mid-generation interruption. Events blocked during initialization are reconsidered automatically, and completed expressions remain available for the existing 1.7-second temporal inference window. If Yes arrives after backend completion, mode C falls back to a post-response revision and preserves the original.

Normal display is unrestricted. To try human-paced display, enable **Feedback-aware display experiment**, set **Display words per second** (for example 8), then send a new question. This delays only visible text, never backend reasoning. The timing panel and exported adaptation kind distinguish genuine HTTP cancellation from stopping buffered display. Keep the separate automatic expression-only experiment disabled for mandatory confirmation.

**Current default:** facial adaptation timing is automatic. Leave Facial feedback set to **Enabled — timing handled automatically**. Confirm the emotion, then choose whether to request a revision. The application handles interruption versus completed-answer revision itself; there is no need to select mid/post mode. Selecting Disabled records feedback only.
