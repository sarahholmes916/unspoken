"""Three-representation, five-seed ablation. Test set is opened only after selection."""
import argparse,json,hashlib,subprocess,shutil,csv
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
import train as T
from train import fit_nn,metrics,probabilities,latency,confidence_policy,model_for,SCHEMA,set_device,describe_device
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPS={'engineered':48,'native':312,'combined':360}
METRICS=['accuracy','macro_precision','macro_recall','macro_f1']
def summarize(runs,partition):
 return {k:{'mean':float(np.mean([r[partition][k] for r in runs])),'std':float(np.std([r[partition][k] for r in runs],ddof=1)) if len(runs)>1 else 0.} for k in METRICS}
def check_data(d,meta):
 if len(d['y'])!=300 or len(meta['excluded_trials'])!=11:raise ValueError('This study requires 300 accepted trials and 11 excluded attempts')
 if set(meta['trial_ids'])&{r['trial_id'] for r in meta['excluded_trials']}:raise ValueError('Rejected trial leaked into data')
 for rep,dim in REPS.items():
  if d[rep].shape!=(300,dim) or not np.isfinite(d[rep]).all():raise ValueError(f'Unexpected {rep} features')
 for split,blocks in [('train',[1,2,3,4]),('validation',[5]),('test',[6])]:
  ix=d[split];expected=np.flatnonzero(np.isin(d['blocks'],blocks))
  if not np.array_equal(ix,expected):raise ValueError('Block split mismatch')
  if not np.array_equal(np.bincount(d['y'][ix],minlength=5),[40 if split=='train' else 10]*5):raise ValueError('Class imbalance')
 np.testing.assert_array_equal(d['combined'],np.concatenate([d['engineered'],d['native']],axis=1))
 for rep in REPS:
  raw=d[rep+'_raw'];m=meta['representations'][rep];np.testing.assert_allclose(m['mean'],raw[d['train']].mean(0),atol=1e-10)
  scale=raw[d['train']].std(0);scale[scale<1e-12]=1;np.testing.assert_allclose(m['scale'],scale,atol=1e-10)
 return True

def run(processed,out,seeds=(11,22,33,44,55)):
 if len(seeds)!=5 or len(set(seeds))!=5:raise ValueError('Specify five distinct seeds')
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 if (out/'results.json').exists():raise ValueError('Choose a new output directory to preserve prior results')
 fig=out/'figures';fig.mkdir(exist_ok=True);checkpoints=out/'checkpoints';checkpoints.mkdir(exist_ok=True);cache=out/'run_cache';cache.mkdir(exist_ok=True)
 d=np.load(Path(processed)/'data.npz');meta=json.loads((Path(processed)/'metadata.json').read_text());check_data(d,meta)
 if not meta.get('supplemental_reviewed'):raise ValueError('Supplemental verification must be reviewed')
 if hashlib.sha256(Path(meta['source']).read_bytes()).hexdigest()!=meta['dataset_sha256']:raise ValueError('Source changed since preprocessing')
 y=d['y'];tr,va,te=(d[k] for k in ['train','validation','test']);runs={};models={};history={};learning=[]
 config={'seeds':list(seeds),'epochs':100,'patience':10,'metric':'validation macro F1','architecture_hidden':[16,8],'dropout':.2,'activation':'ReLU','optimizer':'AdamW','lr':.001,'weight_decay':.01,'batch_size':16,'loss':'cross_entropy','device':str(T.DEVICE),'device_info':describe_device(),'torch':str(torch.__version__),'numpy':np.__version__,'std_ddof':1}
 for rep,dim in REPS.items():
  x=d[rep];runs['nn_'+rep]=[];runs['lr_'+rep]=[]
  for seed in seeds:
   key=f'nn_{rep}_seed{seed}';done=cache/f'{key}.json'
   if done.exists() and (checkpoints/f'{key}.pt').exists():  # resume: completed runs are never repeated
    saved=json.loads(done.read_text());model=model_for(dim);model.load_state_dict(torch.load(checkpoints/f'{key}.pt',map_location='cpu')['state_dict']);model=model.to(T.DEVICE).eval();h=saved['history'];record=saved['record'];models[key]=model;history[key]=h;runs['nn_'+rep].append(record);print(f'Resumed {key} from cache',flush=True)
   else:
    model,h,epoch=fit_nn(x[tr],y[tr],x[va],y[va],seed,100);models[key]=model;history[key]=h
    torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'input_dim':dim,'seed':seed,'best_epoch':epoch,'config':config,'normalization':meta['representations'][rep]},checkpoints/f'{key}.pt')
    record={'seed':seed,'key':key,'best_epoch':epoch,'parameter_count':sum(p.numel() for p in model.parameters()),'training':metrics(y[tr],probabilities(model,x[tr]).argmax(1)),'validation':metrics(y[va],probabilities(model,x[va]).argmax(1)),'latency_ms':latency(lambda z:probabilities(model,z),x[va])};runs['nn_'+rep].append(record)
    done.write_text(json.dumps({'record':record,'history':h}))  # written after the checkpoint so a crash never leaves a cache without weights
   lr=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=seed).fit(x[tr],y[tr]);key=f'lr_{rep}_seed{seed}';models[key]=lr
   (checkpoints/f'{key}.json').write_text(json.dumps({'weights':lr.coef_.tolist(),'biases':lr.intercept_.tolist(),'normalization':meta['representations'][rep],'classes':SCHEMA['classes']}))
   runs['lr_'+rep].append({'seed':seed,'key':key,'parameter_count':int(lr.coef_.size+lr.intercept_.size),'training':metrics(y[tr],lr.predict(x[tr])),'validation':metrics(y[va],lr.predict(x[va])),'latency_ms':latency(lr.predict_proba,x[va])})
   assert next(models[f'nn_{rep}_seed{seed}'].parameters()).device.type==T.DEVICE.type,'NN not on the requested device'
   print(f'Fitted {rep}, seed {seed} on {next(models[f"nn_{rep}_seed{seed}"].parameters()).device}: validation macro F1 {runs["nn_"+rep][-1]["validation"]["macro_f1"]:.4f}',flush=True)
 # Architecture chosen by mean validation score. Tie favors smaller input dimensionality.
 architecture=max(['nn_'+r for r in REPS],key=lambda k:np.mean([r['validation']['macro_f1'] for r in runs[k]]))
 selected=max(runs[architecture],key=lambda r:r['validation']['macro_f1']);rep=architecture[3:];model=models[selected['key']];policy=confidence_policy(probabilities(model,d[rep][va]),y[va])
 selection={'architecture':architecture,'checkpoint':selected['key'],'seed':selected['seed'],'best_epoch':selected['best_epoch'],'architecture_criterion':'highest mean validation macro F1 over five seeds; ties favor smaller input','checkpoint_criterion':'highest validation macro F1 within selected architecture; ties favor first seed','validation':selected['validation'],'mean_validation_macro_f1':summarize(runs[architecture],'validation')['macro_f1'],'policy':policy}
 (out/'selection.json').write_text(json.dumps(selection,indent=2))
 shutil.copyfile(checkpoints/f'{selected["key"]}.pt',out/'selected-checkpoint.pt')
 exported={'format':'unspoken.emotion_model','schema_version':1,'model_id':selected['key'],'representation':rep,'architecture':[REPS[rep],16,8,5],'classes':SCHEMA['classes'],'feature_config':meta['feature_config'],'normalization':meta['representations'][rep],'layers':[{'weights':l.weight.detach().cpu().numpy().tolist(),'biases':l.bias.detach().cpu().numpy().tolist(),'activation':'relu' if i<2 else 'linear'} for i,l in enumerate([model[0],model[3],model[6]])],'policy':policy,'selection':selection,'dataset_sha256':meta['dataset_sha256'],'synthetic':meta['synthetic']}
 (out/'selected-model.json').write_text(json.dumps(exported))
 # Only now obtain final held-out metrics for every frozen checkpoint.
 for name,records in runs.items():
  rep=name[3:];x=d[rep]
  for r in records:
   m=models[r['key']];pred=probabilities(m,x[te]).argmax(1) if name.startswith('nn') else m.predict(x[te]);r['test']=metrics(y[te],pred);r['test_predictions']=pred.tolist()
 rule=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('rule-baseline.mjs')),meta['source']],text=True,encoding='utf-8'));rp=np.array([rule['predictions'].get(t,-1) for t in meta['trial_ids']]);runs['rule_based']=[{'seed':None,'parameter_count':0,'latency_ms':rule['inference_latency_ms'],'validation':metrics(y[va],rp[va]),'test':metrics(y[te],rp[te]),'note':rule['note']}]
 # Same balanced, nested subset per seed for all representations. Refit normalizers on subset only.
 for seed in seeds:
  done=cache/f'learning_seed{seed}.json'
  if done.exists():learning.extend(json.loads(done.read_text()));print(f'Resumed learning curves for seed {seed} from cache',flush=True);continue
  mark=len(learning);rng=np.random.default_rng(seed);order={c:rng.permutation(tr[y[tr]==c]) for c in range(5)}
  for count in [10,20,30,40]:
   subset=np.concatenate([order[c][:count] for c in range(5)])
   for rep in REPS:
    raw=d[rep+'_raw'];mean=raw[subset].mean(0);scale=raw[subset].std(0);scale[scale<1e-12]=1;xs=(raw[subset]-mean)/scale;xv=(raw[va]-mean)/scale
    m,_,_=fit_nn(xs,y[subset],xv,y[va],seed,100);lr=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=seed).fit(xs,y[subset])
    for name,pred in [('nn_'+rep,probabilities(m,xv).argmax(1)),('lr_'+rep,lr.predict(xv))]:learning.append({'model':name,'seed':seed,'training_trials':len(subset),'trial_indices':subset.tolist(),'validation_macro_f1':metrics(y[va],pred)['macro_f1']})
  done.write_text(json.dumps(learning[mark:]));print(f'Learning curves complete: seed {seed}',flush=True)
 report={'study':'Feature representation ablation; engineered signals are derived from native blendshapes, not independent raw information.','config':config,'dataset':meta,'selection':selection,'runs':runs,'summary':{k:{part:summarize(v,part) for part in ['validation','test']} for k,v in runs.items()},'history':history,'learning_curves':learning,'limitations':['Single participant, posed cues; not genuine emotion recognition.','Five seeds reuse the same 50 held-out trials; seed SD is optimization variation, not participant uncertainty.','Combined features contain deterministic redundancy; larger input layer can overfit 200 training trials.','Camera angle is confounded with block/time; retrospective camera reproduction is approximate.','Rule latency excludes detector cost; learned latency excludes temporal extraction.','Logistic lbfgs is effectively deterministic; repeated seeds may give zero SD.']}
 (out/'results.json').write_text(json.dumps(report,indent=2));write_report(report,out)
 try:
  from ablation_figures import make_all;make_all(out)
 except Exception as exc:print('Figure generation failed (results.json is saved; rerun ablation_figures.py):',repr(exc),flush=True)
 d.close();print('Finished. Selection frozen before test evaluation: '+selected['key'],flush=True);return report

def make_figures(report,fig):
 def save(name):plt.tight_layout();plt.savefig(fig/name,dpi=170);plt.close()
 names=list(report['runs']);x=np.arange(len(names))
 for metric in METRICS:
  plt.figure(figsize=(11,4));plt.bar(x,[report['summary'][n]['test'][metric]['mean'] for n in names],yerr=[report['summary'][n]['test'][metric]['std'] for n in names],capsize=3);plt.xticks(x,names,rotation=25,ha='right');plt.ylim(0,1.05);plt.ylabel('Held-out '+metric+' (mean ± sample SD)');save(metric+'_comparison.png')
 for name,records in report['runs'].items():
  matrix=np.mean([r['test']['confusion_matrix'] for r in records],axis=0);plt.figure(figsize=(8,5));plt.imshow(matrix,cmap='Blues');plt.xticks(range(6),SCHEMA['classes']+['Abstain'],rotation=30);plt.yticks(range(5),SCHEMA['classes']);plt.xlabel('Prediction');plt.ylabel('Cue label');plt.title(name+' — mean counts on same 50 test trials')
  for (i,j),value in np.ndenumerate(matrix):plt.text(j,i,f'{value:.1f}',ha='center',va='center')
  save(name+'_confusion.png')
 for metric in ['precision','recall','f1']:
  figobj,ax=plt.subplots(figsize=(12,4));xx=np.arange(5);w=.11
  for i,n in enumerate(names):
   vals=np.array([[r['test']['per_class'][c][metric] for c in SCHEMA['classes']] for r in report['runs'][n]]);ax.bar(xx+(i-3)*w,vals.mean(0),width=w,yerr=vals.std(0,ddof=1) if len(vals)>1 else np.zeros(5),label=n)
  ax.set_xticks(xx,SCHEMA['classes']);ax.set_ylim(0,1.1);ax.set_ylabel(metric);ax.legend(fontsize=7,ncol=3);save('per_class_'+metric+'.png')
 for rep in REPS:
  for metric in ['loss','accuracy']:
   plt.figure()
   for i,(key,h) in enumerate((k,v) for k,v in report['history'].items() if k.startswith('nn_'+rep+'_')):
    plt.plot([r['epoch'] for r in h],[r['train_'+metric] for r in h],color='steelblue',alpha=.4,label='Training seeds' if i==0 else None);plt.plot([r['epoch'] for r in h],[r['validation_'+metric] for r in h],color='darkorange',alpha=.4,label='Validation seeds' if i==0 else None)
   plt.xlabel('Epoch (runs end at early stopping)');plt.ylabel(metric);plt.title(rep);plt.legend();save(rep+'_'+metric+'_curves.png')
 plt.figure(figsize=(10,5))
 for n in names[:-1]:
  vals=[[r['validation_macro_f1'] for r in report['learning_curves'] if r['model']==n and r['training_trials']==count] for count in [50,100,150,200]];means=np.mean(vals,axis=1);sds=np.std(vals,axis=1,ddof=1);plt.errorbar([50,100,150,200],means,yerr=sds,label=n,marker='o',capsize=3)
 plt.xlabel('Class-balanced training trials');plt.ylabel('Validation macro F1 ± seed SD');plt.legend(fontsize=8);save('learning_curves.png')
 plt.figure(figsize=(11,4));plt.bar(x,[np.mean([r['latency_ms'] for r in report['runs'][n]]) for n in names],yerr=[np.std([r['latency_ms'] for r in report['runs'][n]],ddof=1) if len(report['runs'][n])>1 else 0 for n in names],capsize=3);plt.xticks(x,names,rotation=25,ha='right');plt.ylabel('CPU inference milliseconds; excludes feature/detector extraction');save('latency.png')
 plt.figure(figsize=(11,4));plt.bar(x,[report['runs'][n][0]['parameter_count'] for n in names]);plt.xticks(x,names,rotation=25,ha='right');plt.ylabel('Trainable parameter count');save('parameters.png')

def write_report(r,out):
 rows=[]
 for name in r['runs']:
  for part in ['validation','test']:
   for metric in METRICS:rows.append({'method':name,'partition':part,'metric':metric,**r['summary'][name][part][metric]})
 with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Facial feature representation ablation','',r['study'],'',f"Selected architecture: **{r['selection']['architecture']}**. Checkpoint: **{r['selection']['checkpoint']}**, epoch {r['selection']['best_epoch']}.",'','Architecture selected by mean validation macro F1; checkpoint selected by its validation macro F1. Test scores did not select either.','','300 accepted trials; all 11 rejected attempts excluded. Blocks 1–4: 200 training; block 5: 50 validation; block 6: 50 test. Seeds: '+', '.join(map(str,r['config']['seeds']))+'.','','| Method | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | Parameters |','|---|---:|---:|---:|---:|---:|---:|']
 def fmt(x):return f"{x['mean']:.4f} ± {x['std']:.4f}"
 for n in r['runs']:lines.append('| '+n+' | '+fmt(r['summary'][n]['validation']['macro_f1'])+' | '+' | '.join(fmt(r['summary'][n]['test'][k]) for k in METRICS)+' | '+str(r['runs'][n][0]['parameter_count'])+' |')
 lines+=['','SD uses ddof=1 across seeds. Rule-based baseline is a single fixed method; its SD is shown as zero, not estimated from independent runs.','','## Interpretation','',*['- '+x for x in r['limitations']],'','Engineered channels summarize bilateral/weighted facial movements already present in the native channels. Their temporal statistics provide a different inductive bias, not new independent sensor data. Concatenation can help optimization or duplicate correlated predictors; performance must be measured, not assumed.','', 'See figures/ for confusion matrices (mean seed counts, not 250 independent trials), per-class comparisons, all-seed training traces, learning curves, latency and parameter counts.','', 'The selected JSON/checkpoint are offline artifacts; browser support for the extended 48/360-feature representations is a separate integration step.']
 (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--processed',default='training/processed-ablation');p.add_argument('--out',default='training/ablation-results');p.add_argument('--seeds',nargs=5,type=int,default=[11,22,33,44,55]);p.add_argument('--device',default='cpu',help="'cpu' or 'cuda' (raises if CUDA is unavailable; no silent fallback)");a=p.parse_args();set_device(a.device);print('DEVICE',json.dumps(describe_device()),flush=True);run(a.processed,a.out,a.seeds)
