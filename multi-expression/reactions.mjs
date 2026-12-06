const hypotheses = {
  brow_furrow: ['possible_concentration', 'possible_need_for_clarification'],
  smile: ['possible_positive_reaction'],
  squint: ['possible_concentration', 'possible_uncertainty'],
  mouth_opening: ['possible_speaking', 'possible_yawning', 'possible_surprise'],
};
export function interpretReaction(expressionEvents = [], conversationContext = null) {
  const evidence = expressionEvents.filter(e => e?.source === 'mediapipe' && e.status === 'detected' && e.reaction_eligible !== false && !['blink', 'eye_closure'].includes(e.expression));
  const possibilities = [...new Set(evidence.flatMap(e => e.expression === 'raised_eyebrows'
    ? e.supporting_features?.widened_eyes === true ? ['possible_surprise', 'possible_curiosity'] : []
    : hypotheses[e.expression] ?? []))];
  return { possible_reaction: possibilities.length === 1 ? possibilities[0] : 'unknown', hypotheses: possibilities,
    certainty: possibilities.length ? 'tentative' : 'unknown', evidence_event_ids: evidence.map(e => e.id),
    observed_expressions: [...new Set(evidence.map(e => e.expression))],
    conversation_context: conversationContext, requires_user_confirmation: true,
    explanation: 'Facial movement alone cannot establish emotion or intent.' };
}
export function createExpressionFeedback(event, choice, timestamp, note = '') {
  if (!event?.id || !['yes', 'no'].includes(choice) || !Number.isFinite(timestamp)) throw new Error('Invalid expression feedback');
  return { event_id: event.id, expression: event.expression, timestamp, choice, correct: choice === 'yes',
    note: String(note).slice(0, 1000), label_source: 'user_expression_review' };
}
export function createUserFeedback(event, choice, timestamp, note = '') {
  if (!event?.id || !['confused', 'concentrating', 'no_action', 'other'].includes(choice) || !Number.isFinite(timestamp)) throw new Error('Invalid feedback');
  return { event_id: event.id, timestamp, choice, note: String(note).slice(0, 1000),
    reaction_label: { confused: 'needs_clarification', concentrating: 'concentrating', no_action: 'no_action_needed', other: 'other' }[choice],
    label_source: 'user_self_report', confirms_hypothesis: choice === 'confused' || choice === 'concentrating' ? true : choice === 'no_action' ? false : null };
}
export function generateLLMContext(reactionEvent, userFeedback = null, conversationContext = null) {
  const ignored = reactionEvent && (reactionEvent.reaction_eligible === false || ['blink', 'eye_closure'].includes(reactionEvent.expression));
  const interpretation = ignored ? interpretReaction([], conversationContext) : reactionEvent?.interpretation ?? interpretReaction(reactionEvent ? [reactionEvent] : [], conversationContext);
  const feedback = userFeedback?.event_id === reactionEvent?.id && userFeedback?.label_source === 'user_self_report' ? userFeedback : null;
  return { schema_version: 1, event_id: reactionEvent?.id ?? null, timestamp: reactionEvent?.timestamp ?? null,
    observed_expression: reactionEvent?.expression ?? null,
    observation: reactionEvent ? { score: reactionEvent.score, baseline: reactionEvent.baseline, delta: reactionEvent.delta, duration_ms: reactionEvent.duration_ms, source: reactionEvent.source } : null,
    possible_reaction: feedback?.reaction_label ?? interpretation.possible_reaction,
    tentative_hypotheses: interpretation.hypotheses, user_confirmed: feedback?.confirms_hypothesis === true,
    user_feedback: feedback, suggested_action: feedback?.choice === 'confused' ? 'offer_simpler_explanation' : 'none',
    automatic_reprompt_allowed: false, conversation_context: conversationContext,
    ignored_for_prompting: Boolean(ignored), ignore_reason: ignored ? `${reactionEvent.expression}_not_a_reaction_signal` : null,
    event_quality: reactionEvent ? { calibration_method: reactionEvent.calibration_method ?? null, threshold: reactionEvent.threshold ?? null,
      tracking_quality: reactionEvent.tracking_quality ?? null, overlaps_blink: reactionEvent.overlaps_blink ?? null, confidence: reactionEvent.confidence ?? null } : null,
    // Three distinct layers: only layer 3 may be treated as confirmed feedback.
    layers: { observed_movement: reactionEvent && !ignored ? { expression: reactionEvent.expression, score: reactionEvent.score, delta: reactionEvent.delta, duration_ms: reactionEvent.duration_ms } : null,
      possible_interpretation: ignored ? null : { label: interpretation.possible_reaction, hypotheses: interpretation.hypotheses, certainty: interpretation.certainty },
      user_confirmed_reaction: feedback ? { label: feedback.reaction_label, source: feedback.label_source } : null },
    uncertainty: feedback ? 'User self-report; facial evidence is still tentative.' : interpretation.explanation };
}
