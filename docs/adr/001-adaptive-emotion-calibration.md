# ADR 001: User-confirmed emotion feedback and adaptive facial calibration

Date: 2026-12-05
Status: Implemented experimental local workflow; real webcam validation pending.

## Context and decision

Unspoken distinguishes facial movement detection from a hypothesis about the user's emotion. MediaPipe blendshape coefficients are unitless movement scores, not emotion probabilities. Saying No to "Are you confused?" does not establish that the brow detector was wrong. Saying Confused does not establish that any visible movement occurred.

Keep the existing shared tracker, calibration profiles, tabs, Ollama transport, thinking-effort selector and separate thinking/answer streams. Preserve fixed, neutral-only and guided-trial modes; add adaptive personalized mode instead of removing guided-trial mode. No dependency or cloud service is added.

### Figure 1: Runtime pipeline

```mermaid
flowchart TD
  Camera[Shared webcam and MediaPipe] --> Scores[Existing expression scores and blink tracker]
  Scores --> Detector[Existing temporal expression detector]
  Scores --> History[10-second local score buffer]
  Detector --> Question[Configurable emotion question]
  Question --> Yes[Yes: confirmed self-report]
  Question --> No[No: emotion inference error]
  Question --> Unanswered[Unanswered: no feedback label]
  Manual[Did we miss something? emotion buttons] --> Localize[Rank candidate movement segments]
  History --> Localize
  Localize --> Evidence[Preserve score history and alternatives]
  Localize --> Yes
  No --> Evidence
  Yes --> Policy[Interaction mode and safeguards]
  Policy --> Log[No adaptation or suppressed: log only]
  Policy --> Ollama[Confirmed instruction and text conversation only]
  Ollama --> Stream[Separate thinking and answer streams]
  Evidence --> Review[Optional detailed expression correction]
  Review --> Optimize[Weighted temporal replay]
  Optimize --> Approval[Review proposed threshold changes]
  Approval --> Version[Explicit apply: new calibration version]
  Version --> Detector
```

The automatic expression-only interruption experiment remains a separate checkbox, off by default. Its actions are not recorded as confirmed emotions. Normal emotion-driven reprompting requires Yes or an explicit manual emotion button press. No-adaptation mode still collects confirmation. No never cancels a generation. Unanswered prompts are unlabeled. A nonempty thinking chunk qualifies as streaming; accepting feedback can interrupt before any final-answer text exists. Acceptance rechecks mode, generation phase, typing, cooldown, one-adaptation limit and post-response window.

## Data and localization

`ScoreHistory` retains measured frames for 10,000 ms, with a hard cap of 1,200 frames. It expires on insertion and snapshot, including snapshots after camera stop. Each frame stores timestamps, raw blendshapes, expression scores, thresholds, baseline, detector state/event IDs, blink suppression, tracking validity, profile ID/version, mode and calibration/evaluation suppression. Multi-expression detection currently uses raw expression scores and temporal persistence, not numerical smoothing: `smoothed_scores` is null and `smoothing` explicitly documents this. The older single-brow experiment's smoothing remains unchanged.

Manual feedback copies the history before expiration. For each mapped expression, form contiguous runs at least 0.02 above a valid personalized neutral mean. Runs require three frames and 200 ms; gaps over 500 ms, invalid tracking, profile/version transitions, calibration/evaluation capture and blink-overlapping squint intervals break or exclude candidates. No active-threshold crossing is required. Without a calibrated baseline, localization abstains and offers guided calibration.

Rank each candidate by:

```
prominence = max(0, peak - minimum valid surrounding score within 500 ms)
             (use neutral mean if no surrounding observations exist)
rank = prominence * min(1, duration/500ms) * exp(-age/10000ms)
       / (1 + 0.2*mapping_position + competing_expression_fraction)
```

Record onset, offset, peak timestamp/value, median sustained score, neutral baseline, threshold, detector recognition, detector cooldown suppression and heuristic quality. This is a heuristic ranking, not a calibrated probability. Preserve alternatives. The detailed panel allows changing expression/segment, selecting an exact peak on the chart, declaring an emotion without movement, rejecting a segment, or separating emotion errors from movement errors. The timestamp can also be entered directly.

### Figure 2: Below-threshold movement example

```text
score
0.20  ------------------------ active threshold ---------------------
0.18                    /\       candidate peak (not detected)
0.12                ___/  \___
0.04  ............./          \.............. baseline + 0.02
0.02  __________________________________________________ neutral mean
                   onset     offset                         time ->
```

Absence of a meaningful perturbation produces an emotion record only, never a fabricated positive expression sample. Overlapping confirmed feedback with the same emotion/expression is deduplicated. Overlapping training segments share an event identity for minimum-event counting. A recognized event or detector cooldown suppression is not used as a threshold false-negative sample. Controller suppression decisions are additionally available in interaction event logs.

## Training data and objective

Initial adaptive thresholds copy usable guided-trial thresholds when available, otherwise valid original neutral-only thresholds. The original neutral formula is unchanged:

`min(0.95, max(0.03, mean + 3 * max(SD, 0.01)))`

The separate legacy brow experiment retains its original formula. For locally recorded calibration sessions, group neutral/rest frames and deliberate holds into temporal segments. Exclude the first 400 ms of holds and first 600 ms of rests. Other expression holds are not negatives; blink holds provide negative examples. Original segments have weight 1. Imported profiles without original recordings cannot reconstruct training data from statistics; gather new reliable feedback or run guided calibration.

| Evidence | Label | Weight |
|---|---|---:|
| Original deliberate expression | Positive | 1 |
| Original neutral/rest/blink segment | Negative | 1 |
| Confirmed emotion with detected movement | Supporting positive | 0.5 |
| Automatically localized missed movement | Candidate positive | 0.5 |
| Rejected emotion confirmation | Weak negative | 0.1 |
| Explicit missed/corrected expression | Positive | 1 |
| Explicit false expression detection | Negative | 1 |
| Expression correct, emotion wrong | No expression-training label | 0 |
| Emotion without movement / discarded segment | No expression-training label | 0 |

Explicit misclassification can provide a negative for the original expression and a positive for the corrected expression. Synthetic feedback is excluded from threshold optimization and error recommendations.

For each expression, replay each segment through `detectExpressions` and `createEventTracker`, retaining uncertainty margin, persistence, duration, gap and blink suppression. A segment is predicted positive if replay produces an event. Frames are not independently weighted training observations.

```
FPR(T) = sum(weight of negative segments producing events) / sum(negative weights)
FNR(T) = sum(weight of positive segments producing no event) / sum(positive weights)
L(T) = wFP*FPR(T) + wFN*FNR(T) + lambda*(T-current)^2
```

Require both classes, at least three distinct usable feedback events for that expression and some evidence stronger than rejected emotion inference alone. Jointly evaluate conflicting samples. Search 41 evenly spaced thresholds within the allowed change interval; compare with the exact current threshold. Propose only a strict loss improvement. Expressions without sufficient evidence retain their thresholds. Training loss is not independent accuracy.

| Configuration in `ADAPTIVE_DEFAULTS` | Default |
|---|---:|
| History duration / frame cap | 10 seconds / 1,200 |
| Error monitoring window | 5 minutes |
| Errors before recommendation | 3 |
| Distinct feedback events per expression | 3 |
| Recommendation cooldown | 60 seconds |
| Maximum relative change | 20% |
| FP / FN / deviation weights | 1 / 1 / 1 |

Change radius is `0.20 * max(current, 0.01)`; the 0.01 reference floor permits small changes near zero. Bounds are 0–0.95. Parameters are exported and configurable in the module/constructor. Emotion mappings are editable in the UI as validated JSON; candidate expressions may overlap across emotions. Order expresses relative relevance.

## Review, versioning and evaluation

A recommendation never changes a threshold. The review shows affected expression, errors, usable examples, old/new threshold and sensitivity direction, with expandable evidence. Apply, keep, guided recalibration, revert and reset are explicit actions. Missing supported improvements lead to guided calibration, including when emotion mapping errors dominate.

Applying thresholds leaves the LLM generation running. Reset the detector and require a valid below-threshold state before accumulating new events, preventing a threshold change alone from creating an immediate event. Versions record time, old/new thresholds and sample IDs. Profile changes archive adaptive state; returning to a profile restores its history. Revert and reset create auditable versions.

### Figure 3: Calibration lifecycle

```mermaid
stateDiagram-v2
  Initial --> Collecting: Select profile
  Collecting --> Review: Errors or manual review
  Review --> Collecting: Keep current
  Review --> Guided: Insufficient reliable evidence
  Guided --> Initial: New calibration profile
  Review --> Adaptive: Explicit Apply
  Adaptive --> Collecting: Continue interaction
  Adaptive --> Previous: Revert
  Adaptive --> Initial: Reset to original
```

JSON and interaction CSV include feedback, segments, weights, corrections, versions, recommendations, decisions and original/revised responses. Frame exports retain adaptive/initial predictions and version alongside existing fields. Part 8 adds a fixed/initial/adaptive comparison on subsequent prompted recordings. Recording frames are excluded from feedback optimization. Guided calibration's existing independent evaluation remains available. Self-report feedback and optimization loss are training observations, not independent facial/emotional accuracy measurements.

All adaptive data is local and contains no images/video. Existing optional part-7 event photos remain separate and excluded from exports; this feature neither creates nor trains on them. Only instruction text and conversation context reach Ollama. Data remains in memory until export; reload clears it.

## Validation and limitations

Automated tests cover buffer expiration, localization below threshold, invalid/blink rejection, competing temporal candidates, no visible movement, deduplication, suppression, weighted optimization in both directions, conflicting/insufficient evidence, weak emotion inference, bounded updates, versions/rollback, JSON/CSV serialization, consent and thinking-only interruption. Browser tests exercise the actual DOM with synthetic frames and a stubbed chat stream. The separate live Ollama test checks real answer/thinking streaming and HTTP cancellation.

No actual webcam trial has been performed for adaptive calibration. Candidate localization, emotion mappings and weighting are research heuristics requiring participant validation. A weak or ambiguous movement may not be localized. Temporal replay models movement detection, not the LLM's typing/post-response policy. The detailed history chart is an inspection aid; invalid frames are excluded from training. Imported statistical profiles have no recoverable original recordings. The 1,200-frame safety cap can shorten the time horizon at unusually high frame rates. Session exports can grow with retained feedback segments; they are not a persistent database.

## Manual acceptance walkthrough

1. Start Ollama and `python serve.py` in `Unspoken`; open the local app and Ctrl+F5.
2. Start webcam. Run quick neutral calibration or guided expression calibration in part 6; select a calibrated mode in part 8.
3. In LLM Interaction select GPT-OSS, High thinking and mid-response mode. Leave the experimental automatic checkbox off.
4. Ask a substantial question. During thinking, simulate a brow event to test consent wiring: No leaves streaming intact; on a fresh question Yes interrupts and starts the revised answer. Simulated events never train calibration.
5. For real training, produce movements and answer emotion prompts. Try manual Confused/Pleased/etc. A suitable past movement is selected automatically; without one the emotion is still saved.
6. Open detailed feedback. Inspect the score plot and alternatives, select a peak/segment, and explicitly correct the movement label when necessary.
7. After three relevant errors, review recalibration. A threshold proposal additionally needs sufficient distinct usable events, both classes and improved training loss. Otherwise use guided recalibration.
8. Inspect current/proposed thresholds, apply, then test revert/reset. The chat generation must continue. Relax your face before the next movement.
9. Record a subsequent part-8 experiment for the fixed/initial/adaptive comparison. Export interaction JSON/CSV and full detector JSON before reload.
10. Repeat consent checks in no-adaptation and post-response modes. Verify no-adaptation records Yes without generating another answer; post-response Yes revises only within the configured window.

### Verification recorded for this change

- `npm.cmd test`: 89/89 unit tests passed.
- `npm.cmd run test:browser`: 56/56 browser checks passed (synthetic frames; Chrome required execution outside the restricted sandbox).
- `node tests/live-ollama.mjs`: passed real local answer streaming, separate thinking output, and first-token HTTP cancellation with the installed GPT-OSS model.
- No real webcam trial was performed. These checks do not establish emotional inference accuracy or participant-level improvement.

### Files changed

- `multi-expression/adaptive.mjs`: rolling history, localization, feedback evidence, optimization and versioning.
- `multi-expression/dashboard.mjs`, `detection.mjs`: shared-tracker integration, adaptive mode, original calibration samples, subsequent-recording comparison and detector exports.
- `llm/controller.mjs`, `ui.mjs`: consent workflow, manual feedback adaptation, generation calibration snapshots and chat integration.
- `llm/adaptive-ui.mjs`, `export.mjs`: feedback/recalibration controls, score plot and structured CSV records.
- `tests/adaptive.test.mjs`, `tests/llm.test.mjs`, `tests/browser/harness.html`, `tests/browser/run.mjs`: regression coverage and isolated browser test profiles.
- `README.md`, `LLM_SETUP.md`, this ADR: usage, exact methodology and limitations.
