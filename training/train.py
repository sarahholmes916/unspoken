"""Train reproducible CPU models; select by validation macro F1, never test labels."""
import argparse,copy,json,os,random,time,subprocess,platform,hashlib
import sklearn
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,accuracy_score,log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from features import SCHEMA

DEVICE=torch.device('cpu')
def set_device(name):
    """Select the training/evaluation device. Requesting CUDA without a working CUDA build raises; it never falls back silently."""
    global DEVICE
    if name.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f'--device {name} requested but torch.cuda.is_available() is False. torch {torch.__version__} (built with CUDA: {torch.version.cuda}). '
                               'A "+cpu" build cannot use the GPU: install a CUDA build (e.g. pip install torch --index-url https://download.pytorch.org/whl/cu130) or run training/.venv-gpu.')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')  # required for deterministic cuBLAS; must precede first CUDA kernel
    DEVICE=torch.device(name);return DEVICE
def describe_device():
    info={'device':str(DEVICE),'torch':str(torch.__version__),'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available()}
    if DEVICE.type=='cuda':
        p=torch.cuda.get_device_properties(DEVICE);info.update(gpu_name=p.name,vram_total_gb=round(p.total_memory/2**30,2),vram_free_gb=round(torch.cuda.mem_get_info(DEVICE)[0]/2**30,2),compute_capability=f'{p.major}.{p.minor}',cudnn=torch.backends.cudnn.version())
    return info
def sync():
    if DEVICE.type=='cuda':torch.cuda.synchronize(DEVICE)
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def model_for(dim):return nn.Sequential(nn.Linear(dim,16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,8),nn.ReLU(),nn.Dropout(.2),nn.Linear(8,5))
def metrics(y,p):
    precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=list(range(5)),zero_division=0)
    matrix=np.zeros((5,6),dtype=int)
    for a,b in zip(y,p):matrix[int(a),int(b) if b>=0 else 5]+=1
    return {'accuracy':float(np.mean(y==p)),'macro_precision':float(np.mean(precision)),'macro_recall':float(np.mean(recall)),'macro_f1':float(np.mean(f1)),'per_class':{name:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i])} for i,name in enumerate(SCHEMA['classes'])},'confusion_matrix':matrix.tolist(),'prediction_coverage':float(np.mean(p>=0)),'abstention_rate':float(np.mean(p<0))}
def probabilities(model,x):
    model.eval()
    with torch.no_grad():return torch.softmax(model(torch.as_tensor(x,dtype=torch.float32,device=next(model.parameters()).device)),dim=1).cpu().numpy()
def fit_nn(x,y,xv,yv,seed,epochs=100):
    seed_all(seed);model=model_for(x.shape[1]).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=.001);lossfn=nn.CrossEntropyLoss();tx=torch.tensor(x,dtype=torch.float32,device=DEVICE);ty=torch.tensor(y,dtype=torch.long,device=DEVICE);vx=torch.tensor(xv,dtype=torch.float32,device=DEVICE);vy=torch.tensor(yv,dtype=torch.long,device=DEVICE)
    best=-1;best_state=None;stale=0;history=[];best_epoch=0
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(y)).to(DEVICE)  # CPU generator: batch order is identical on CPU and GPU
        for idx in order.split(16):opt.zero_grad();loss=lossfn(model(tx[idx]),ty[idx]);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():tl=model(tx);vl=model(vx);train_loss=lossfn(tl,ty).item();val_loss=lossfn(vl,vy).item();tp=tl.argmax(1).cpu().numpy();vp=vl.argmax(1).cpu().numpy()
        score=metrics(yv,vp)['macro_f1'];history.append({'epoch':epoch+1,'train_loss':train_loss,'validation_loss':val_loss,'train_accuracy':float(np.mean(tp==y)),'validation_accuracy':float(np.mean(vp==yv)),'validation_macro_f1':score,'train_macro_f1':metrics(y,tp)['macro_f1']})
        if score>best+1e-12:best=score;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;stale=0
        else:stale+=1
        if stale>=10:break
    model.load_state_dict(best_state);model.eval();return model,history,best_epoch

def latency(fn,x):
    for _ in range(5):fn(x[:1])
    sync();times=[]
    for _ in range(100):sync();start=time.perf_counter();fn(x[:1]);sync();times.append((time.perf_counter()-start)*1000)  # synchronize so async CUDA kernels are fully timed
    return float(np.median(times))
def abstain(p,threshold,margin):
    ordered=np.sort(p,axis=1);return np.where((ordered[:,-1]>=threshold)&(ordered[:,-1]-ordered[:,-2]>=margin),p.argmax(1),-1)
def confidence_policy(p,y):
    # Validation-only sweep; abstentions count as errors. Tie prefers a larger reject region.
    best=(-1,0,0)
    for threshold in [0,.3,.4,.5,.6,.7,.8]:
        for margin in [0,.05,.1,.2]:
            score=metrics(y,abstain(p,threshold,margin))['macro_f1'];candidate=(score,threshold,margin)
            if candidate>best:best=candidate
    return {'threshold':best[1],'margin':best[2],'validation_macro_f1_with_abstention':best[0],'method':'validation_grid_macro_f1_abstentions_count_as_errors','calibrated_probabilities':False}
FIGURE_SYNTHETIC=False
def save_plot(path):
    if FIGURE_SYNTHETIC:plt.gcf().suptitle('SYNTHETIC SOFTWARE TEST ? not participant results',fontsize=10,color='darkred')
    plt.tight_layout();plt.savefig(path,dpi=160);plt.close()
def run(processed,out,seed=42,epochs=100,learning=True):
    processed=Path(processed);out=Path(out);out.mkdir(parents=True,exist_ok=True);fig=out/'figures';fig.mkdir(exist_ok=True);meta=json.loads((processed/'metadata.json').read_text());d=np.load(processed/'data.npz');y=d['y'];tr,va,te=(d[k] for k in ['train','validation','test']);results={};models={};histories={};config={'device':str(DEVICE),'seed':seed,'activation':'ReLU','dropout':.2,'optimizer':'AdamW','learning_rate':.001,'weight_decay':.01,'batch_size':16,'loss':'CrossEntropyLoss','max_epochs':epochs,'patience':10,'checkpoint_metric':'validation_macro_f1','device':str(DEVICE),'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'sklearn':sklearn.__version__}
    if meta.get('supplemental') and not meta.get('supplemental_reviewed'):raise ValueError('Supplemental verification review is required before training')
    if hashlib.sha256(Path(meta['source']).read_bytes()).hexdigest()!=meta['dataset_sha256']:raise ValueError('Source dataset changed after preprocessing; preprocess again')
    if any(set(y[idx])!=set(range(5)) for idx in [tr,va,te]):raise ValueError('Each partition must contain all five classes')
    for rep in ['engineered','native']:
        x=d[rep];model,history,best_epoch=fit_nn(x[tr],y[tr],x[va],y[va],seed,epochs);name='nn_'+rep;models[name]=model;histories[name]=history
        torch.save({'state_dict':model.state_dict(),'input_dim':x.shape[1],'config':config,'best_epoch':best_epoch},out/f'{name}.pt')
        results[name]={'training':metrics(y[tr],probabilities(model,x[tr]).argmax(1)),'training_loss':history[best_epoch-1]['train_loss'],'validation_loss':history[best_epoch-1]['validation_loss'],'validation':metrics(y[va],probabilities(model,x[va]).argmax(1)),'parameter_count':sum(p.numel() for p in model.parameters()),'inference_latency_ms':latency(lambda z:probabilities(model,z),x[va]),'best_epoch':best_epoch}
        lr=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=seed).fit(x[tr],y[tr]);models['lr_'+rep]=lr;results['lr_'+rep]={'training':metrics(y[tr],lr.predict(x[tr])),'training_loss':float(log_loss(y[tr],lr.predict_proba(x[tr]),labels=list(range(5)))),'validation_loss':float(log_loss(y[va],lr.predict_proba(x[va]),labels=list(range(5)))),'validation':metrics(y[va],lr.predict(x[va])),'parameter_count':int(lr.coef_.size+lr.intercept_.size),'inference_latency_ms':latency(lr.predict_proba,x[va])}
        (out/f'lr_{rep}.json').write_text(json.dumps({'weights':lr.coef_.tolist(),'biases':lr.intercept_.tolist(),'classes':lr.classes_.tolist(),'features':meta['representations'][rep]}),encoding='utf-8')
    selected=max(['nn_engineered','nn_native'],key=lambda n:results[n]['validation']['macro_f1']);rep=selected.removeprefix('nn_');model=models[selected];policy=confidence_policy(probabilities(model,d[rep][va]),y[va])
    # Freeze model selection and policy before evaluating the held-out partition.
    (out/'selection.json').write_text(json.dumps({'selected':selected,'criterion':'validation macro F1','policy':policy},indent=2),encoding='utf-8')
    rule=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('rule-baseline.mjs')),meta['source']],text=True,encoding='utf-8'))
    rp=np.asarray([rule['predictions'].get(t,-1) for t in meta['trial_ids']]);results['rule_based']={'validation':metrics(y[va],rp[va]),'test':metrics(y[te],rp[te]),'note':rule['note'],'parameter_count':0,'inference_latency_ms':rule['inference_latency_ms']}
    for name,m in models.items():
        r=name.split('_',1)[1];x=d[r];pred=probabilities(m,x[te]).argmax(1) if name.startswith('nn') else m.predict(x[te]);results[name]['test']=metrics(y[te],pred)
        if name.startswith('nn'):
            valid=np.isfinite(d[r+'_event_relative'][te]).all(1);cp=np.full(len(te),-1);cp[valid]=probabilities(m,d[r+'_event_relative'][te][valid]).argmax(1) if valid.any() else np.array([],dtype=int)
            results[name]['event_relative_test']=metrics(y[te],cp)
    results[selected]['test_with_abstention']=metrics(y[te],abstain(probabilities(model,d[rep][te]),policy['threshold'],policy['margin']))
    layers=[{'weights':m.weight.detach().cpu().numpy().tolist(),'biases':m.bias.detach().cpu().numpy().tolist(),'activation':'relu' if i<2 else 'linear'} for i,m in enumerate([model[0],model[3],model[6]])]
    exported={'format':'unspoken.emotion_model','schema_version':1,'model_id':f'{selected}-seed{seed}-{meta["dataset_sha256"][:12]}','synthetic':meta['synthetic'],'representation':rep,'architecture':[len(meta['representations'][rep]['mean']),16,8,5],'classes':SCHEMA['classes'],'layers':layers,'normalization':meta['representations'][rep],'feature_config':SCHEMA['features'],'policy':policy,'selection':{'metric':'validation_macro_f1','score':results[selected]['validation']['macro_f1']},'dataset_sha256':meta['dataset_sha256']}
    for model_name in ['nn_engineered','nn_native']:
        model_rep=model_name.removeprefix('nn_');other=models[model_name];pack=copy.deepcopy(exported)
        pack.update(model_id=f'{model_name}-seed{seed}-{meta["dataset_sha256"][:12]}',representation=model_rep,architecture=[d[model_rep].shape[1],16,8,5],normalization=meta['representations'][model_rep],policy=confidence_policy(probabilities(other,d[model_rep][va]),y[va]),layers=[{'weights':layer.weight.detach().cpu().numpy().tolist(),'biases':layer.bias.detach().cpu().numpy().tolist(),'activation':'relu' if i<2 else 'linear'} for i,layer in enumerate([other[0],other[3],other[6]])],selection={'metric':'validation_macro_f1','score':results[model_name]['validation']['macro_f1']})
        (out/f'{model_name}-model.json').write_text(json.dumps(pack),encoding='utf-8')
        (out/f'{model_name}-parity.json').write_text(json.dumps({'raw_features':d[model_rep+'_raw'][va[:5]].tolist(),'probabilities':probabilities(other,d[model_rep][va[:5]]).tolist(),'tolerance':1e-5}),encoding='utf-8')
    (out/'selected-model.json').write_text(json.dumps(exported),encoding='utf-8')
    parity_raw=d[rep+'_raw'][va[:5]];npred=probabilities(model,d[rep][va[:5]])
    (out/'parity.json').write_text(json.dumps({'raw_features':parity_raw.tolist(),'probabilities':npred.tolist(),'tolerance':1e-5}),encoding='utf-8')
    curves=[]
    if learning:
        per_class=min(sum(y[tr]==k) for k in range(5))
        for size in sorted(set([max(1,per_class//4),max(1,per_class//2),max(1,3*per_class//4),per_class])):
            rng=np.random.default_rng(seed);sub=np.concatenate([rng.permutation(tr[y[tr]==k])[:size] for k in range(5)])
            for r in ['engineered','native']:
                raw=d[r+'_raw'];mean=raw[sub].mean(0);scale=raw[sub].std(0);scale[scale<1e-12]=1;xs=(raw[sub]-mean)/scale;xv=(raw[va]-mean)/scale
                m,_,_=fit_nn(xs,y[sub],xv,y[va],seed,epochs);lr=LogisticRegression(max_iter=2000,random_state=seed).fit(xs,y[sub])
                for name,pred in [('nn_'+r,probabilities(m,xv).argmax(1)),('lr_'+r,lr.predict(xv))]:curves.append({'model':name,'training_trials':len(sub),'validation_macro_f1':metrics(y[va],pred)['macro_f1']})
    report={'warning':'Synthetic software verification only.' if meta['synthetic'] else 'Single-participant posed, cue-labeled proof of concept; not evidence of genuine emotion recognition.','selected':selected,'config':config,'dataset':meta,'methods':results,'history':histories,'learning_curves':curves,'confidence_policy':policy}
    (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    figures(report,fig,meta)
    print(f'Saved models, selection, results and figures to {out}. Selected {selected} by validation macro F1.');return report

def figures(report,fig,meta):
    global FIGURE_SYNTHETIC
    FIGURE_SYNTHETIC=meta['synthetic']
    for name,h in report['history'].items():
        for metric in ['loss','accuracy']:
            plt.figure();plt.plot([r['epoch'] for r in h],[r['train_'+metric] for r in h],label='Training');plt.plot([r['epoch'] for r in h],[r['validation_'+metric] for r in h],label='Validation');plt.xlabel('Epoch');plt.ylabel(metric);plt.title(name);plt.legend();save_plot(fig/f'{name}_{metric}.png')
        m=report['methods'][name]['test'];plt.figure(figsize=(8,5));matrix=np.array(m['confusion_matrix']);plt.imshow(matrix,cmap='Blues');plt.xticks(range(6),SCHEMA['classes']+['Abstain'],rotation=30);plt.yticks(range(5),SCHEMA['classes']);plt.xlabel('Predicted');plt.ylabel('Cue label');plt.title(name+' held-out trials');
        for (i,j),v in np.ndenumerate(matrix):plt.text(j,i,str(v),ha='center',va='center')
        save_plot(fig/f'{name}_confusion.png')
    names=list(report['methods']);plt.figure(figsize=(9,4));plt.bar(names,[report['methods'][n]['test']['macro_f1'] for n in names]);plt.xticks(rotation=20);plt.ylim(0,1);plt.ylabel('Held-out macro F1');save_plot(fig/'comparison.png')
    plt.figure(figsize=(9,4));names=[n for n in names if report['methods'][n]['inference_latency_ms'] is not None];plt.bar(names,[report['methods'][n]['inference_latency_ms'] for n in names]);plt.xticks(rotation=20);plt.ylabel('Inference ms (CPU); rules use recorded events, models use features');save_plot(fig/'latency.png')
    plt.figure(figsize=(9,4));x=np.arange(5)
    for i,n in enumerate(['nn_engineered','nn_native']):plt.bar(x+i*.35,[report['methods'][n]['test']['per_class'][c]['f1'] for c in SCHEMA['classes']],width=.35,label=n)
    plt.xticks(x+.175,SCHEMA['classes']);plt.ylabel('Held-out per-class F1');plt.ylim(0,1);plt.legend();save_plot(fig/'per_emotion.png')
    if report['learning_curves']:
        plt.figure()
        for name in sorted(set(r['model'] for r in report['learning_curves'])):
            rows=[r for r in report['learning_curves'] if r['model']==name];plt.plot([r['training_trials'] for r in rows],[r['validation_macro_f1'] for r in rows],marker='o',label=name)
        plt.xlabel('Balanced training trials');plt.ylabel('Validation macro F1');plt.legend();save_plot(fig/'learning_curves.png')
    data=json.loads(Path(meta['source']).read_text(encoding='utf-8-sig'))
    figobj,axes=plt.subplots(5,1,figsize=(10,12))
    for c,ax in zip(SCHEMA['classes'],axes):
        t=next(t for t in data['trials'] if t['accepted'] and t['emotion']==c)
        for k in SCHEMA['engineered']:ax.plot([f['elapsed_ms']/1000 for f in t['frames']],[f['expression_scores'][k] if f['tracking_valid'] else np.nan for f in t['frames']],label=k)
        ax.axvspan(2,4,alpha=.15,color='green');ax.set_title(c);ax.set_ylabel('Score')
    axes[0].legend(fontsize=7);axes[-1].set_xlabel('Seconds');save_plot(fig/'representative_signals.png')
    t=next(t for t in data['trials'] if t['accepted'] and t['emotion']=='Confused');cal=data['calibrations'][t['calibration_key']]['profile'];k='brow_furrow';times=[f['elapsed_ms']/1000 for f in t['frames']];scores=np.array([f['expression_scores'][k] if f['tracking_valid'] else np.nan for f in t['frames']]);plt.figure();plt.plot(times,scores,label='Raw');plt.plot(times,scores-cal['expressions'][k]['mean'],label='Neutral baseline subtracted');plt.axvspan(2,4,alpha=.1);plt.legend();plt.xlabel('Seconds');plt.ylabel(k);save_plot(fig/'baseline_subtraction.png')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--processed',default='training/processed');p.add_argument('--out',default='training/results');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=100);p.add_argument('--skip-learning-curves',action='store_true');p.add_argument('--device',default='cpu',help="'cpu' or 'cuda'; cuda raises if unavailable");a=p.parse_args();set_device(a.device);print(json.dumps(describe_device()),flush=True);run(a.processed,a.out,a.seed,a.epochs,not a.skip_learning_curves)
