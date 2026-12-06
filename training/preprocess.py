"""Usage: python training/preprocess.py DATASET.json --out training/processed"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from features import SCHEMA,feature_names,extract,event_relative_trial

def validate(data,allow_incomplete=False):
    if data.get('format')!=SCHEMA['format'] or data.get('schema_version')!=1 or data.get('schema')!=SCHEMA:raise ValueError('Dataset schema/channel ordering mismatch')
    accepted=[];seen=set();ids=set();rejected=[]
    for t in data['trials']:
        if t['trial_id'] in ids:raise ValueError('Duplicate trial ID')
        ids.add(t['trial_id'])
        if not t['accepted']:continue
        if t['slot'] in seen:raise ValueError('Duplicate accepted slot')
        seen.add(t['slot'])
        if t['emotion'] not in SCHEMA['classes'] or t['label']!=SCHEMA['classes'].index(t['emotion']) or t['block'] not in range(1,7):raise ValueError('Invalid label or block')
        if t['label_source']!='deliberately_performed_cue_labeled':raise ValueError('Natural feedback must be evaluated separately')
        if t['phase_boundaries']!={'neutral':[0,1000],'transition':[1000,2000],'hold':[2000,4000],'relax':[4000,5000]} or t['retained_interval_ms']!=[2000,4000]:raise ValueError('Unexpected phase boundaries')
        cal=data['calibrations'][t['calibration_key']]
        if cal['profile']['profile_id']!=t['profile_id'] or cal['version']!=t['calibration_version'] or not cal['recordings']:raise ValueError('Missing calibration association/recordings')
        for group,channels in [('native_features',SCHEMA['native']),('expressions',SCHEMA['engineered'])]:
            for k in channels:
                stat=cal['profile'][group][k]
                if not all(isinstance(stat[q],(int,float)) and np.isfinite(stat[q]) for q in ['mean','std']):raise ValueError('Missing neutral statistics')
        prev=-float('inf');valid=[]
        for f in t['frames']:
            ts=f['timestamp_ms'];elapsed=f['elapsed_ms']
            if ts<=prev or abs(ts-t['start_ms']-elapsed)>.01 or not 0<=elapsed<5000:raise ValueError('Nonmonotonic/invalid timestamps')
            prev=ts
            if list(f['blendshapes'])!=SCHEMA['native'] or list(f['expression_scores'])!=SCHEMA['engineered']:raise ValueError('Frame channel ordering mismatch')
            if f['profile_id']!=t['profile_id'] or f['calibration_version']!=t['calibration_version']:raise ValueError('Frame calibration mismatch')
            if f['tracking_valid']:
                values=list(f['blendshapes'].values())+list(f['expression_scores'].values())
                if not all(isinstance(x,(int,float)) and np.isfinite(x) and 0<=x<=1 for x in values):raise ValueError('Invalid scores marked valid')
                valid.append(f)
        stable=[f for f in valid if 2000<=f['elapsed_ms']<4000]
        quality=len(valid)>=50 and len(valid)/max(1,len(t['frames']))>=.8 and len(stable)>=20 and stable[-1]['elapsed_ms']-stable[0]['elapsed_ms']>=1600 and valid[-1]['elapsed_ms']-valid[0]['elapsed_ms']>=4500 and all(b['elapsed_ms']-a['elapsed_ms']<=500 for a,b in zip(valid,valid[1:]))
        if not quality:rejected.append({'trial_id':t['trial_id'],'reason':'insufficient_tracking'});continue
        accepted.append(t)
    counts={str(b):[sum(t['block']==b and t['label']==k for t in accepted) for k in range(5)] for b in range(1,7)}
    if not allow_incomplete and any(v!=[10]*5 for v in counts.values()):raise ValueError(f'Expected 10 accepted trials/class/block after quality checks; found {counts}; flagged {rejected}')
    return accepted,counts,rejected

def add_combined(arrays,meta):
    for suffix in ['', '_raw', '_event_relative']:
        arrays['combined'+suffix]=np.concatenate([arrays['engineered'+suffix],arrays['native'+suffix]],axis=1)
    e,n=(meta['representations'][k] for k in ['engineered','native'])
    meta['representations']['combined']={'feature_names':['engineered:'+x for x in e['feature_names']]+['native:'+x for x in n['feature_names']],'mean':e['mean']+n['mean'],'scale':e['scale']+n['scale']}

def preprocess(path,out,allow_incomplete=False,reviewed_supplemental=False):
    SCHEMA['engineered']=['brow_furrow','raised_eyebrows','smile','squint','mouth_opening']
    path=Path(path);data=json.loads(path.read_text(encoding='utf-8-sig'));trials,counts,rejected=validate(data,allow_incomplete)
    supplemental=bool(data.get('retrospective'))
    if supplemental:
        if not reviewed_supplemental:raise ValueError('Review the retrospective verification JSON first, then explicitly pass --reviewed-supplemental')
        import copy
        extra=['frowning','lip_pressing','eye_widening']
        SCHEMA['engineered']=data['retrospective']['engineered_channels']
        if SCHEMA['engineered']!=['brow_furrow','raised_eyebrows','smile','squint','mouth_opening']+extra:raise ValueError('Unexpected enriched feature order')
        for t in trials:
            old=data['calibrations'][t['calibration_key']];new={**old,'profile':copy.deepcopy(old['profile'])}
            new['profile']['expressions'].update(t['supplemental']['neutral'])
            key=t['calibration_key']+'-retrospective-'+t['trial_id'];data['calibrations'][key]=new;t['calibration_key']=key
            for f in t['frames']:f['expression_scores'].update(f['supplemental']['raw_scores'])
    arrays={};blocks=np.asarray([t['block'] for t in trials]);y=np.asarray([t['label'] for t in trials],dtype=np.int64)
    masks={split:np.flatnonzero(np.isin(blocks,bs)) for split,bs in SCHEMA['split'].items()}
    if any(len(v)==0 for v in masks.values()):raise ValueError('All three block partitions require accepted trials')
    meta={'supplemental_reviewed':reviewed_supplemental,'supplemental':supplemental,'schema_version':1,'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':str(path.resolve()),'synthetic':data.get('synthetic',False),'participant_id':data['participant_id'],'session_id':data['session_id'],'classes':SCHEMA['classes'],'counts':counts,'flagged':rejected,'trial_ids':[t['trial_id'] for t in trials],'splits':{k:v.tolist() for k,v in masks.items()},'split_blocks':SCHEMA['split'],'feature_config':SCHEMA['features'],'excluded_trials':[{'trial_id':t['trial_id'],'reason':t.get('rejection_reason')} for t in data['trials'] if not t['accepted']],'representations':{}}
    for rep in ['engineered','native']:
        x=np.stack([extract(t['frames'],data['calibrations'][t['calibration_key']],rep) for t in trials]);train=x[masks['train']];mean=train.mean(0);scale=train.std(0);scale[scale<1e-12]=1
        arrays[f'{rep}_raw']=x;arrays[rep]=(x-mean)/scale
        meta['representations'][rep]={'feature_names':feature_names(rep),'mean':mean.tolist(),'scale':scale.tolist()}
        causal=np.full(x.shape,np.nan)
        for i,t in enumerate(trials):
            event=event_relative_trial(t)
            if event:
                try:causal[i]=extract(event[0],data['calibrations'][t['calibration_key']],rep,event[1])
                except ValueError:pass
        arrays[f'{rep}_event_relative']=(causal-mean)/scale
    add_combined(arrays,meta)
    arrays.update(y=y,blocks=blocks,**masks)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'data.npz',**arrays);(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    for rep in ['engineered','native','combined']:
        import csv
        with (out/f'{rep}_features.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['trial_id','block','label']+meta['representations'][rep]['feature_names']);w.writerows([t['trial_id'],t['block'],t['label'],*row] for t,row in zip(trials,arrays[f'{rep}_raw']))
    print(f'Processed {len(y)} accepted trials into {out}; originals unchanged.');return meta
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--out',default='training/processed');p.add_argument('--allow-incomplete',action='store_true');p.add_argument('--reviewed-supplemental',action='store_true');a=p.parse_args();preprocess(a.dataset,a.out,a.allow_incomplete,a.reviewed_supplemental)
