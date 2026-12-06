# Presentation plan — Unspoken

## Slide 3: Goals and audience
- Current LLMs see what a user types, but usually cannot observe facial reactions.
- Build opt-in camera processing that detects changes in facial movements and eventually offers explanations when clarification may be helpful.
- Initial target audience: students using AI tutors.

## Slide 4: Pipeline
Webcam → MediaPipe face blendshapes → moving-average reaction detector → tentative feedback signal → contextual prompt policy → LLM answer.
- Current demo implements webcam, blendshapes, signal detection, charting, and evaluation.
- LLM reprompting remains future work.

## Slide 5: Baseline
- Monitor mean of `browDownLeft` and `browDownRight`.
- Fixed threshold of `0.40` used as a starting point; adjust only **before** a controlled run.
- Guided experiment: 18 seconds neutral; eight 2-second rest/3-second furrow trials.
- Show a screenshot of the app's results table and a raw-signal graph after running a real webcam test.

## Slide 6: One development iteration
- Baseline uses instantaneous score; iteration uses a trailing average over eight frames.
- Compare raw vs smoothed precision, recall, number of false alarms, detected trials, and cue-to-detection delay.
- What improvement means: ideally fewer false alarms, without excessive missed movements or slower response.
- A synthetic software preview exists, but it is NOT experimental evidence; do not present its metrics as participant results.

## Slide 7: Plans for improvement
- Calibrate to each user's resting expression; detect changes from their baseline.
- Gather manually annotated movement onsets and test across head angles and lighting.
- Add multiple expression-related signals and possibly OpenFace comparisons.
- Integrate a chat UI with a conservative clarification policy, cooldowns, and user consent.

## Slide 8: Timeline
- Sept. 27–Oct. 10: Scope, research, facial detector, preliminary baseline and smoothing software test.
- Oct.–early Nov.: Validate human webcam tracking and connect to LLM.
- Nov.: Evaluate and refine detection/interaction quality.
- Dec. 10: Final demonstration and research presentation.

## What to say during the live demo (~60 seconds)
> The webcam tracks facial blendshape scores rather than claiming to read the user's emotions. Blue is the raw brow-lowering score and green is the smoothed score. A fixed threshold is my baseline, and temporal smoothing is the first development iteration. I use a guided movement protocol to quantify false triggers, detection and delay. After validating the detector on webcam video, I plan to connect the signal to conversational context so the LLM can offer clarification without assuming that a facial movement means confusion.

## Evidence checklist
- [ ] Screenshot of own webcam with face landmark overlay (not the Google demo)
- [ ] Real CSV or JSON from a guided run
- [ ] Copy actual numbers from the app into Slides 5 and 6
- [ ] Optional score plot created with `analyze_results.py`
- [ ] Mention limitations and privacy / consent
