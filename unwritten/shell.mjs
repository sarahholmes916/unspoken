// unwritten. shell: navigation, presentation mode, and read-only panels (live analysis, reaction timeline).
// It only reads state exposed by the existing modules; it never changes detection, inference or adaptation behavior.
import { scoreExpression } from '../multi-expression/detection.mjs';
const $ = id => document.getElementById(id);
const SIGNALS = [['brow_furrow', 'Brow furrow'], ['raised_eyebrows', 'Brow raise'], ['smile', 'Smile'], ['squint', 'Squint'], ['mouth_opening', 'Mouth opening'], ['frowning', 'Frowning'], ['lip_pressing', 'Lip pressing'], ['eye_widening', 'Eye widening']];
const SUPP = new Set(['frowning', 'lip_pressing', 'eye_widening']);
const fmt = (x, d = 2) => Number.isFinite(x) ? x.toFixed(d) : '—';
const pct = x => Number.isFinite(x) ? Math.round(x * 100) + '%' : null;
const clock = t => new Date(t).toLocaleTimeString([], { hour12: false });
const TL = { facial_event: ['Facial reaction detected', 'reaction'], emotion_prediction: ['Network prediction', 'pred'], openface_result: ['OpenFace analysis completed', 'pred'], confirmation_offered: ['Confirmation offered', 'offer'], emotion_confirmed: ['Confirmation accepted', 'pred'], accepted: ['Adaptation accepted', 'pred'], adaptation_requested: ['Adaptation requested', 'pred'], restart: ['Adapted response started', 'pred'], rejected: ['Confirmation declined', 'bad'], expired: ['Confirmation expired', 'bad'], completed: ['Response completed', ''], confirmed_without_adaptation: ['Confirmed, continued without adaptation', ''], manual_without_adaptation: ['Continued without adaptation', ''], buffered_display_stopped: ['Generation interrupted', 'bad'], interrupted: ['Generation interrupted', 'bad'] };

export function mountShell({ mountLLM, mountCollection, detector }) {
  const panel = $('llm-panel'), app = mountLLM(panel, detector), collection = mountCollection($('emotion-panel'), detector);
  const { controller, supp } = app;
  let suppThresholds = {}; document.addEventListener('supplemental-thresholds', e => { suppThresholds = e.detail.thresholds ?? {}; });
  let nn = null, rule = null; document.addEventListener('unwritten-prediction', e => { const d = e.detail; if (d.kind === 'nn') nn = { ...d, at: Date.now() }; else rule = { ...d, at: Date.now() }; });

  document.querySelectorAll('h2').forEach(h => { h.textContent = h.textContent.replace(/^\d+[a-z]?\s*\/\s*/, ''); });
  // Structure: column titles, live-analysis card, technical-details drawer.
  const aside = panel.querySelector('aside'), human = Object.assign(document.createElement('h2'), { className: 'col-title', textContent: 'Human' });
  aside.prepend(human);
  const ai = Object.assign(document.createElement('h2'), { className: 'col-title', textContent: 'AI' }); panel.prepend(ai);
  const live = document.createElement('section'); live.id = 'unw-live';
  live.innerHTML = `<h2 class="col-title" style="margin-bottom:8px">Facial Feedback</h2><div class="unw-status" id="unw-chips"></div><div class="unw-emotion idle" id="unw-emotion">Neutral</div><div class="unw-sub" id="unw-emotion-sub">No reaction detected yet</div>
  <div class="unw-grid"><div class="unw-box"><small>Personalized network</small><b id="unw-nn">—</b><small id="unw-nn-conf"></small></div><div class="unw-box"><small>OpenFace</small><b id="unw-of">Not running</b><small id="unw-of-sub"></small></div>
  <div class="unw-box"><small>Agreement</small><b id="unw-agree">—</b><small id="unw-agree-sub"></small></div><div class="unw-box"><small>Latency</small><b class="mono" id="unw-lat">—</b><small id="unw-lat-sub"></small></div></div>
  <div class="unw-au" id="unw-au"></div><h2 class="col-title" style="margin-top:10px">Live Analysis</h2><div class="unw-bars" id="unw-bars"></div><div class="unw-sub" id="unw-profile" style="margin-top:8px"></div>`;
  $('llm-camera-slot').after(live);
  const tech = document.createElement('details'); tech.id = 'unw-tech'; tech.innerHTML = '<summary>Technical details</summary>';
  for (const id of ['llm-live', 'llm-prediction', 'llm-thresholds']) { const n = $(id); if (n) { n.style.display = 'block'; tech.append(n); } }
  aside.append(tech);
  const guided = $('llm-guided-details'); if (guided) guided.querySelector('summary').textContent = 'Calibration (required before facial events are detected)';
  const bars = $('unw-bars'); bars.innerHTML = SIGNALS.map(([id, label]) => `<div class="unw-bar" data-id="${id}"><span>${label}</span><div class="track"><div class="fillx"></div><div class="mark" hidden></div></div><span class="val">—</span></div>`).join('');

  // Timeline
  const tl = $('timeline'); tl.innerHTML = '<header><b>Reaction timeline</b><span id="tl-hint">Waiting for facial reactions</span><button id="tl-toggle" type="button">Collapse</button></header><div class="tl-strip" id="tl-strip"></div><pre class="tl-detail" id="tl-detail"></pre>';
  $('tl-toggle').onclick = () => { tl.classList.toggle('collapsed'); $('tl-toggle').textContent = tl.classList.contains('collapsed') ? 'Expand' : 'Collapse'; };

  // Navigation
  const views = { llm: 'llm-panel', experiment: 'calibration-panel', emotion: 'emotion-panel' }, camera = $('camera').closest('section'), guidedRoot = $('multi-guided-root');
  // The calibration saves a personalized profile; live detection only uses it outside fixed-threshold mode, so switch automatically (one-time, only from the default).
  document.addEventListener('guided-frames', () => { const m = $('multi-mode'); if (m && m.value === 'fixed') { m.value = 'personalized'; m.dispatchEvent(new Event('change', { bubbles: true })); } });
  const select = name => {
    const view = name === 'settings' ? 'llm' : name;
    app.show(false); if (view === 'llm' || view === 'experiment') app.show(true); collection.show(view === 'emotion');
    if (view === 'experiment') { $('cal-camera').append(camera); if (guidedRoot) $('cal-guided').append(guidedRoot); }
    for (const [k, p] of Object.entries(views)) $(p).hidden = k !== view;
    $('experiment-panel').hidden = true;
    for (const k of ['llm', 'experiment']) $(`${k}-tab`).setAttribute('aria-selected', String(k === name));
    document.body.classList.toggle('settings-open', name === 'settings');
    tl.hidden = view !== 'llm';
  };
  for (const k of ['llm', 'experiment']) $(`${k}-tab`).onclick = () => select(k);
  const pres = $('presentation-toggle');
  pres.onclick = () => { const on = document.body.classList.toggle('presentation'); pres.setAttribute('aria-pressed', String(on));  };
  const hash = location.hash.slice(1); if (hash.includes('presentation')) pres.click();
  select({ calibration: 'experiment' }[hash.replace('presentation', '')] ?? 'llm');

  function refresh() {
    const lv = app.getLive?.() ?? {}, now = Date.now();
    const conn = $('llm-connection')?.textContent ?? '', c = $('conn-status');
    c.className = 'conn ' + (/installed/.test(conn) ? 'ok' : /Cannot|not installed/.test(conn) ? 'bad' : ''); c.lastChild.textContent = /installed/.test(conn) ? 'Local · Ollama connected' : /Cannot|not installed/.test(conn) ? 'Local · Ollama unavailable' : 'Local';
    // expression bars
    const history = detector.adaptive?.history?.snapshot?.(now) ?? [], last = [...history].reverse().find(f => f.valid && f.raw);
    for (const [id] of SIGNALS) {
      const row = bars.querySelector(`[data-id="${id}"]`); let score = null, t = null;
      if (SUPP.has(id)) { t = suppThresholds[id]?.threshold; score = last ? scoreExpression(last.raw, id) : null; } else { const e = lv.expressions?.[id]; score = e?.score; t = e?.threshold; }
      const scale = Math.max(Number.isFinite(t) ? t * 2.5 : 0, (score ?? 0) * 1.1, .05);
      row.querySelector('.fillx').style.width = Number.isFinite(score) ? Math.min(100, score / scale * 100) + '%' : '0';
      const mark = row.querySelector('.mark'); mark.hidden = !Number.isFinite(t); if (!mark.hidden) mark.style.left = Math.min(100, t / scale * 100) + '%';
      row.classList.toggle('over', Number.isFinite(t) && Number.isFinite(score) && score > t);
      row.querySelector('.val').textContent = fmt(score, 3); row.title = Number.isFinite(t) ? `Personalized threshold ${fmt(t, 3)}` : 'No threshold yet (calibrate)';
    }
    $('unw-profile').textContent = `Profile: ${lv.profile_name ?? 'none'} · threshold mode ${lv.mode ?? '—'} · marker = personalized threshold`;
    // prediction summary
    const logs = controller.logs, ofRec = [...logs].reverse().find(l => l.type === 'openface_result'), p = nn?.prediction;
    const fresh = x => x && now - x.at < 20000;
    const emotion = fresh(nn) && !p?.pending && !p?.abstained ? p.emotion : fresh(rule) ? rule.emotion : null;
    const em = $('unw-emotion'); em.textContent = emotion ?? 'Neutral'; em.classList.toggle('idle', !emotion);
    $('unw-emotion-sub').textContent = emotion ? (fresh(nn) ? `${nn.label} prediction (needs your confirmation)` : `${rule.label}: ${rule.expression} → ${rule.emotion ?? 'unmapped'}`) : (fresh(nn) && p?.abstained ? `Uncertain — network abstained (${p.reason})` : 'No reaction detected');
    $('unw-nn').textContent = fresh(nn) ? (p.pending ? 'Collecting evidence…' : p.abstained ? 'Abstained' : p.emotion) : '—';
    $('unw-nn-conf').textContent = fresh(nn) && Number.isFinite(p?.confidence) ? `raw softmax score ${pct(p.confidence)} (uncalibrated)` : 'select a neural-network provider';
    const ofOn = ['openface', 'hybrid'].includes($('llm-inference').value);
    $('unw-of').textContent = ofRec?.openface_emotion ?? (ofOn ? 'Waiting for a reaction' : 'Not running');
    $('unw-of-sub').textContent = ofRec?.openface_emotion ? `${ofRec.openface_frames_used ?? '?'} frame(s) · own emotion vocabulary` : ofRec?.status && ofOn ? ofRec.status : 'choose OpenFace or Hybrid';
    const rel = ofRec && ofRec.nn_emotion ? ofRec.relation : null;
    $('unw-agree').textContent = rel ? ({ agree: 'Agree', disagree: 'Disagree', 'non-comparable': 'Not comparable', nn_abstained: 'Network abstained' }[rel] ?? rel) : '—';
    $('unw-agree-sub').textContent = rel ? (ofRec.mapping ?? 'approximate label mapping') : 'needs both models';
    const lat = p && !p.pending ? p : null;
    $('unw-lat').textContent = Number.isFinite(lat?.detector_to_classifier_ms) ? `${lat.detector_to_classifier_ms} ms` : '—';
    $('unw-lat-sub').textContent = lat ? `expression → prediction · network compute ${fmt(lat.nn_compute_ms, 2)} ms` : 'expression → prediction';
    const aus = Object.entries(ofRec?.action_units ?? {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3);
    $('unw-au').textContent = aus.length ? 'OpenFace action units (raw): ' + aus.map(([k, v]) => `${k.split(' - ')[0]} ${fmt(v)}`).join(' · ') : '';
    // status chips
    const active = lv.events?.some?.(e => !e.ended_at), chips = [[lv.live ? 'Tracking active' : 'Camera off', lv.live ? 'on' : 'warn'], [fresh(nn) && p?.pending ? 'Collecting evidence' : '', 'on'], [active ? 'Reaction detected' : '', 'on'], [controller.pending ? 'Awaiting confirmation' : '', 'warn'], [fresh(nn) && p?.abstained ? 'Uncertain' : '', 'warn'], [!emotion && !active && !controller.pending ? 'Neutral' : '', ''], [controller.transition || controller.turn?.last_adaptation && controller.busy ? 'Adaptation in progress' : '', 'on']];
    $('unw-chips').innerHTML = chips.filter(c => c[0]).map(c => `<span class="unw-chip ${c[1]}">${c[0]}</span>`).join('');
    // adapted answers
    panel.querySelectorAll('[data-generation]').forEach(n => n.classList.toggle('adapted', /^Adapted/.test(n.querySelector('h4')?.textContent ?? '')));
    // timeline
    const evs = logs.filter(l => TL[l.type]).slice(-14), strip = $('tl-strip'), sig = evs.map(e => e.timestamp + e.type).join();
    if (strip.dataset.sig !== sig) {
      strip.dataset.sig = sig; strip.replaceChildren(...evs.map(e => {
        const [label, kind] = TL[e.type], d = document.createElement('div'); d.className = 'tl-ev k-' + kind;
        const detail = e.type === 'facial_event' ? e.event?.expression?.replace(/_/g, ' ') : e.type === 'emotion_prediction' ? [e.emotion, pct(e.confidence)].filter(Boolean).join(' ') : e.type === 'openface_result' ? e.openface_emotion : e.type === 'emotion_confirmed' ? e.emotion : '';
        const lat = e.type === 'emotion_prediction' ? [Number.isFinite(e.detector_to_classifier_ms) ? `expression→prediction ${e.detector_to_classifier_ms} ms` : '', Number.isFinite(e.nn_compute_ms) ? `network ${fmt(e.nn_compute_ms, 1)} ms` : ''].filter(Boolean).join(' · ') : e.type === 'openface_result' ? (Number.isFinite(e.openface_latency_ms) ? `OpenFace ${Math.round(e.openface_latency_ms)} ms` : '') : e.type === 'emotion_confirmed' && Number.isFinite(e.emotion_confirmation_ms) ? `${Math.round(e.emotion_confirmation_ms)} ms to confirm` : e.type === 'restart' && Number.isFinite(e.cancel_restart_ms) ? `cancel→restart ${Math.round(e.cancel_restart_ms)} ms` : '';
        d.innerHTML = `<small>${clock(e.timestamp)}</small>`; d.append(label + (detail ? ' · ' + detail : '')); if (lat) { const s = document.createElement('span'); s.textContent = ' ' + lat; s.style.display = 'block'; d.append(s); } return d;
      })); strip.scrollLeft = strip.scrollWidth;
      $('tl-hint').textContent = evs.length ? `${evs.length} recent events` : 'Waiting for facial reactions';
      $('tl-detail').textContent = evs.map(e => `${clock(e.timestamp)}  ${e.type}`).join('\n');
    }
  }
  setInterval(refresh, 300);
  return { select, app };
}
