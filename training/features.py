"""Reproducible temporal features. No threshold/detection state is a model input."""
import json
from pathlib import Path
import numpy as np
SCHEMA=json.loads((Path(__file__).resolve().parents[1]/'emotion/schema.json').read_text(encoding='utf-8-sig'))
STATS=SCHEMA['statistics']
def feature_names(representation):
    return [f'{channel}:{stat}' for channel in SCHEMA[representation] for stat in STATS]
def extract(frames, calibration, representation, stable=(2000,4000)):
    cfg=SCHEMA['features']; names=SCHEMA[representation]; key='expression_scores' if representation=='engineered' else 'blendshapes'
    stats=calibration['profile']['expressions' if representation=='engineered' else 'native_features']
    out=[]
    for name in names:
        rows=[(float(f['elapsed_ms']),float(f[key][name])) for f in frames if f['tracking_valid'] and isinstance(f[key].get(name),(float,int)) and np.isfinite(f[key][name])]
        hold=[v for t,v in rows if stable[0]<=t<stable[1]]
        if len(hold)<cfg['min_stable_frames']: raise ValueError('Insufficient stable frames')
        ht=[t for t,v in rows if stable[0]<=t<stable[1]]
        if ht[-1]-ht[0]<cfg['min_stable_coverage_ms']: raise ValueError('Insufficient stable coverage')
        mu=float(stats[name]['mean']);sd=float(stats[name]['std']);criterion=mu+cfg['sigma_multiplier']*max(sd,cfg['std_floor'])
        duration=0.;velocity=0.;window=[];previous=None;smoothed_previous=None
        for t,v in rows:
            if previous and t-previous[0]>cfg['max_gap_ms']: window=[];smoothed_previous=None
            window=[(a,b) for a,b in window if t-a<=cfg['smooth_window_ms']];window.append((t,v));smooth=sum(b for a,b in window)/len(window)
            if previous and 0<t-previous[0]<=cfg['max_gap_ms']:
                dt=(t-previous[0])/1000
                if previous[1]>criterion: duration+=dt
                if smoothed_previous is not None and t<stable[1]:velocity=max(velocity,(smooth-smoothed_previous)/dt)
            previous=(t,v);smoothed_previous=smooth
        out.extend([float(np.mean(hold)),float(np.max(hold)),float(np.std(hold)),float(np.mean(hold))-mu,duration,velocity])
    return np.asarray(out,dtype=np.float64)
def event_relative_trial(trial):
    """Causal event-relative view, evaluated separately from controlled boundaries."""
    events=[e for e in trial.get('events',[]) if e.get('expression') in SCHEMA['engineered'] and e.get('detection_start_time') is not None]
    if not events:return None
    onset=min(e['detection_start_time'] for e in events)-trial['start_ms'];end=min(5000,onset+2000)
    rows=[]
    for f in trial['frames']:
        if max(0,onset-1000)<=f['elapsed_ms']<end:rows.append({**f,'elapsed_ms':f['elapsed_ms']-onset+1000})
    return rows,(1000,end-onset+1000)
