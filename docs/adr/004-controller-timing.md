# ADR 004: Event timing, late confirmation, and feedback-aware display

Status: implemented, 2026-12-06. Models, training datasets, ablation results, calibration formulas, and OpenFace classifiers are unchanged. No neural network retraining was performed.

## Problem and decision

The controller used to mark an event as seen before checking temporary safeguards. It could therefore lose a reaction during model initialization or typing. The UI only enumerated active expressions, although the temporal network waits at least 1,700 ms after expression onset. Confidence was frozen at detector activation. A confirmation accepted after generation completed was recorded without revising the answer.

Use explicit per-turn lifecycle records and preserve completed expressions and their numeric evidence. A user-confirmed reaction can cancel an active backend request or revise a completed response. Backend completion and display completion are independent. Normal unrestricted generation and display remain the default. The optional feedback-aware display experiment never slows backend generation, adds fabricated tokens, or extends actual reasoning.

```mermaid
flowchart TD
    A[Shared MediaPipe tracker] --> B[Timestamped scores and expression event]
    B --> C[Bounded event evidence: includes completed expressions]
    C --> D[Existing 1700 ms temporal observation requirement]
    D --> E[Feature extraction]
    E --> F[Existing trained NN and abstention policy]
    B --> G[Optional asynchronous OpenFace comparison]
    G --> H[Numeric result tagged with event and original turn]
    F --> I[Controller safeguards and confirmation offer]
    I --> J{User confirms?}
    J -->|No or unanswered| K[No adaptation]
    J -->|Yes| L{Backend still generating?}
    L -->|Yes| M[Abort active HTTP request and request revision]
    L -->|No| N[Post-response revision; preserve original answer]
    M --> O[Actual generated thinking and answer streams]
    N --> O
    O --> P[Immediate display by default]
    O --> Q[Optional paced reveal of received text]
```

OpenFace is not a dependency of the NN-to-confirmation path. Its existing asynchronous request remains independent; event and turn identifiers are captured when scheduled. Late results are marked `stale_turn` and cannot adapt another question. OpenFace's separate emotion vocabulary and local image service are preserved. The new event-evidence store contains numeric measurements only; it does not add image or video recording.

## Lifecycle and retention

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> evaluating: evidence or generation progresses
    evaluating --> pending: temporary safeguard
    evaluating --> offered: confident and eligible
    evaluating --> resolved: classifier abstains
    offered --> resolved: Yes or No
    pending --> expired: age or previous turn
    evaluating --> expired: age or previous turn
    offered --> expired: age or new question
```

`InteractionController.events` holds up to 400 records. Only pending/evaluating events are reconsidered, including on the first actual thinking **or** answer token, backend completion, and the 150 ms UI tick. Offered events cannot create duplicate prompts. Rejected or confirmed events are resolved. New questions expire earlier records; onset before the question is ineligible. User Stop expires existing records. Unanswered expiry is not negative feedback.

The dashboard exposes the last 10 seconds of completed and active events with the calibration ID/version captured at activation. `EventEvidence` retains up to 200 records for 30 seconds, with at most 1,200 timestamped numeric frames per record. It keeps measurements from onset minus 1,000 ms through onset plus 2,100 ms so an expression can end while the observation window continues. It clears on a new question. Existing 10-second history remains unchanged.

Inference still uses the original feature definitions, trained weights, normalization, quality requirements, and threshold/abstention policy. The causal hold interval starts at onset and ends at the lesser of the latest measurement and onset plus 2,000 ms. The minimum wait remains 1,700 ms. This change removes the requirement that the expression *remain active* until prediction; it does not assert that short expressions match the training distribution. Invalid frames and mismatched calibration identity are filtered by the existing inference path. No accuracy claim is made.

Detector confidence is refreshed on active tracking frames. Each event retains `initial_confidence`, `peak_confidence`, and `final_confidence`, plus current `confidence`. These are score-minus-threshold heuristics, not emotion probabilities. Updated blink/quality/confidence evidence is also checked when accepting an offer.

## Confirmation and generation

All normal emotion adaptation requires Yes or explicit manual emotion feedback. No, unanswered offers, blink suppression, typing safeguards, duplicate-event protection remain effective; repeated confirmed adaptations are allowed. The explicitly labelled legacy automatic expression-only experiment remains off by default; learned emotion predictions always require confirmation.

Mode A records confirmation without adaptation. Mode B defers offers until completion and can use a reaction that began during generation. Mode C offers during streaming (including thinking-only streaming) and falls back to post-response revision if the backend has finished. An already offered confirmation stays available until its event expires, even if generation finishes. Newly offered post-completion reactions must be inside the post-response window.

`backend_status` tracks initialization, streaming, completion, errors, or cancellation requested. Ollama's `done` marker is authoritative even before transport cleanup finishes. `status` remains available for existing exports. `display_status` independently tracks reveal progress. A cancellation requests abort of the real HTTP stream; the UI does not claim to have measured the instant that GPU work stops. Revision after completion never aborts an already completed request. Original full answers and actual reasoning text remain archived.

The display experiment reveals only received thinking and answer text at an approximate whitespace-delimited word rate. It does not manufacture tokenizer boundaries or reasoning. Stopping buffered display is logged separately. Turn settings are captured at Send; changes to pacing apply to the next question.

## Parameters

| Setting | Default | Meaning |
|---|---:|---|
| `feedbackAware` | false | Enable experimental pacing controls for a turn |
| `displayWordsPerSecond` | 0 | Unrestricted; UI accepts 0–100; positive rate only takes effect with experiment enabled |
| `eventTtlMs` | 30000 | Maximum controller event age from detector activation |
| `postWindowMs` | 15000 | Window for new offers after backend completion |
| `minMs` | 500 | Required observed expression duration |
| `cooldownMs` | 0 | Optional adaptation cooldown; disabled by default |
| `minMargin` | 0.05 | Current detector confidence margin requirement |
| UI poll | 150 ms | Updates evidence and reevaluates safeguards |
| Temporal evidence wait | 1700 ms | Existing model input policy; unchanged |

## Timing definitions and exports

All durations are milliseconds unless explicitly suffixed `_ns`. Wall-clock timestamps associate detector events and user interaction; `performance.now()` measures local extraction/network execution. Missing measurements are null/absent, not invented zero-latency observations.

| Measurement | Definition |
|---|---|
| `onset_to_detector_ms` | Detector activation timestamp minus sustained-expression onset |
| `detector_to_classifier_ms` | Prediction wall time minus detector activation; includes observation wait and polling |
| `feature_extraction_ms` | Frame preparation, supplemental score derivation, temporal statistics |
| `nn_compute_ms` | Standardization, network forward pass, softmax and abstention |
| `openface_latency_ms` | Local service-reported inference duration; round trip exported separately |
| `onset_to_offer_ms` | Confirmation offer time minus expression onset |
| `user_confirmation_ms` | Yes/No time minus offer time |
| `confirmation_to_request_ms` | Confirmation to cancellation request, or immediate revision decision after completion |
| `confirmation_to_revision_request_ms` | Confirmation to starting replacement request, including cancellation cleanup |
| `confirmation_to_first_adapted_token_ms` | Confirmation to first actual adapted thinking or answer chunk |
| `confirmation_to_first_adapted_answer_ms` | Confirmation to first actual adapted answer chunk |
| `backend_duration_ms` | Request start to Ollama done/transport completion, or cancellation request; includes load and transport |
| `available_interruption_window_ms` | First real token to backend completion/cancellation request; never display duration |

Ollama's optional `total_duration`, `load_duration`, and `eval_duration` are retained under `backend_metrics` with nanosecond names. An `adaptation_requested` record distinguishes `mid_generation` from `post_response_revision`, records whether backend cancellation was requested, and separately records buffered display interruption. Turn and generation data preserve original/revised responses. Interaction JSON schema 3 and CSV include event lifecycle, confidence snapshots, predictions, timing, and OpenFace result records. Existing adaptive calibration exports remain intact.

## Measured checks

See [controller-timing-measurements.json](../controller-timing-measurements.json). This is a local Node benchmark with **synthetic numeric facial histories**, 20 warm-up runs and 100 measured runs per saved classifier. It is not webcam, browser rendering, or independent classification evaluation.

| Saved representation | Mean feature extraction | Mean NN compute | Mean combined computation |
|---|---:|---:|---:|
| Engineered 48 | 0.172 ms | 0.010 ms | 0.182 ms |
| Native 312 | 0.686 ms | 0.037 ms | 0.723 ms |
| Combined 360 | 0.548 ms | 0.037 ms | 0.585 ms |

Ordering, JIT warm-up, and measurement noise affect comparisons; these results are not an architecture selection experiment. The important difference is the 1,700 ms observation requirement versus sub-millisecond mean local computation.

One real warm local `gpt-oss:20b` request at high thinking effort, prompt `Reply with only OK.`, completed in 352.18 ms. First actual token arrived at 247.33 ms, first answer at 347.58 ms, leaving 104.84 ms from first token to completion. This single deliberately short request is not representative of longer questions. It demonstrates why short responses can finish before facial classification and human confirmation. A separate live smoke check received thinking text and cancelled the HTTP stream on its first actual token.

OpenFace health reported a ready CUDA service, but no webcam image was submitted for this benchmark: its actual inference time remains unmeasured. Human confirmation latency, real expression onset/detector latency, and end-to-end webcam adaptation latency likewise require a real trial. The UI and exports now record them when observed. Do not treat synthetic clock tests as those measurements.

Regression coverage includes the four original failures, duplicate offers, stale turns, expiry, typing/blinks, backend done before transport cleanup, confirmation during thinking, paced display versus backend cancellation, delayed OpenFace association, and CSV lifecycle/timing preservation. Run `npm.cmd test`, `npm.cmd run test:browser`, and `node tests/live-ollama.mjs`. Reproduce compute and short-generation timing with `node tests/measure-controller-timing.mjs --ollama` (overwrites only the diagnostic measurement JSON, not training results).

## Manual trial

1. Run `python serve.py` in `Unspoken`, then open `http://localhost:8000/Unspoken_Calibration_Experiment.html`. Reload an already open page to load the new modules.
2. Open LLM Interaction, start the shared webcam, and select/complete the existing calibration. Select the desired trained classifier and mode C. Leave the automatic expression-only experiment off.
3. Ask a longer question. Make an expression for at least the configured 500 ms and then relax. Allow the existing temporal window to complete. An ended expression must still be eligible for classification and confirmation. Yes during actual generation should request cancellation and a revised answer; No must not cancel.
4. Ask a short question and confirm after its answer has finished. The original must remain archived; the adaptation kind must be `post_response_revision` with `backend_cancel_requested: false`.
5. For the optional display experiment, enable Feedback-aware display and choose e.g. 8 words/s **before Send**. Observe backend completion while display is still streaming. A late Yes should stop buffered display and revise, without claiming backend interruption.
6. In hybrid mode, repeat with OpenFace enabled. NN confirmation must not wait for OpenFace. Check event/turn identifiers in exports, especially when starting a new question before OpenFace finishes.
7. Export interaction JSON/CSV and inspect the timing panel. Compare real observation and confirmation delays with the real backend interruption window before deciding whether shorter-window retraining is justified.

## Implementation and verification record

- `llm/controller.mjs`: lifecycle, safeguards on acceptance, retry, late revision, backend/display state, pacing, timing.
- `llm/evidence.mjs`: bounded per-turn event and numeric evidence retention.
- `llm/ui.mjs`: retained-event inference, optional pacing controls, separate timing display and schema-3 exports.
- `llm/ollama.mjs`: authoritative backend done callback and optional server duration metadata.
- `llm/openface-ui.mjs`, `openface/client.mjs`: independent result timing, event/turn association, numeric exports.
- `multi-expression/events.mjs`, `multi-expression/dashboard.mjs`: current/initial/peak/final confidence, original calibration identity, recent completed events.
- `emotion/inference.mjs`: extraction and NN execution measurements without feature/weight changes.
- `llm/export.mjs`: lifecycle CSV rows alongside existing interaction and adaptive calibration records.
- `tests/controller-timing.test.mjs`, `tests/llm.test.mjs`, `tests/browser/harness.html`: regressions and workflow checks.
- `tests/measure-controller-timing.mjs`: reproducible diagnostic benchmark; output in `docs/controller-timing-measurements.json`.
- `README.md`, `LLM_SETUP.md`, this ADR: usage, design, and measurement documentation.

Verification: 128/128 unit tests, 77/77 browser checks (synthetic camera data), and live Ollama answer/thinking/first-token HTTP abort smoke test passed. Targeted controller tests were also rerun after refining cancellation timestamp placement. No real webcam trial was performed.

Update: expression-event cooldown also defaults to 0 ms. Distinct events can trigger successive confirmations and revisions within the same question. A held expression remains one event; rejected/resolved events cannot retrigger. Confirmation, persistence, blink and typing safeguards remain.


## Original reaction passage and separate revision consent

The normal workflow now requires two decisions. The first Yes confirms the emotion and records positive calibration feedback exactly once. The second question asks whether the user wants a revision and previews the associated passage. Its Yes permits cancellation/revision; its No records `revision_declined` without changing the positive emotion label. Unanswered revision offers never cancel or reprompt. No-adaptation mode records the emotion without offering a revision. Explicit manual emotion selections also offer revision consent. The separately labelled legacy automatic expression-only experiment is unchanged.

Each generation retains a bounded display-position history (60 seconds, at most 2,400 timestamped answer/thinking offsets). At first observation of an event, the controller selects the last display position at or before `detection_start_time`, then freezes up to 1,200 preceding answer characters as `reaction_context`. This works when detector activation and neural classification occur later, and excludes backend text still buffered by paced display. Original turn, generation, offsets, and sample timestamp accompany the passage in logs and adaptation exports. Subsequent evidence and confirmation delays do not replace it. Thinking-only onset or missing history produces an explicit unavailable/empty answer passage; the prompt must not invent one.

The prompt asks the LLM to address the frozen passage within the original question. The previous generated answer is still supplied for comparison. This is a visible-text-position proxy, not eye tracking: the app cannot know the precise sentence the user was reading or account for human reaction delay. The second confirmation previews the captured window so this association is visible to the user.

`emotion_confirmation_ms` measures the first decision; `reprompt_confirmation_ms` measures the second decision. Cancellation/request and first-adapted-token timing start at revision consent. Tests cover positive emotion feedback without reprompting, declining revision, original-onset passage targeting after backend completion, and exclusion of unrevealed buffered text.

## Automatic adaptation timing (default)

The normal interface now offers Enabled (automatic timing) or Disabled (record only); there is no mid/post decision. After emotion confirmation and separate revision consent, the controller cancels an active generation or revises a completed answer using the original reaction passage. New reactions remain eligible after completion until the next question, without the legacy 15-second post-response cutoff. Individual events still expire after 30 seconds, and duplicate-event, blink, typing, and first-token safeguards remain. Legacy mid/post modes are retained internally for existing experimental tests and exports.
