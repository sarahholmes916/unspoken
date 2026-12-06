import sys,json,unittest,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from features import SCHEMA,extract,feature_names
from preprocess import preprocess,validate
import torch
import train as T
from train import model_for,fit_nn,probabilities,metrics,confidence_policy
ROOT=Path(__file__).resolve().parents[1]
class Features(unittest.TestCase):
 def setUp(self):
  self.cal={'profile':{'expressions':{k:{'mean':.02,'std':.01} for k in SCHEMA['engineered']},'native_features':{k:{'mean':.02,'std':.01} for k in SCHEMA['native']}}}
  self.frames=[{'elapsed_ms':t,'tracking_valid':True,'expression_scores':{k:(.2 if 2000<=t<4000 else .02) for k in SCHEMA['engineered']},'blendshapes':{k:(.2 if 2000<=t<4000 else .02) for k in SCHEMA['native']}} for t in range(0,5000,50)]
 def test_temporal_dimensions_and_baseline(self):
  for rep,dim in [('engineered',30),('native',312)]:
   x=extract(self.frames,self.cal,rep);self.assertEqual(len(x),dim);self.assertEqual(len(feature_names(rep)),dim);np.testing.assert_allclose(x[:5],[.2,.2,0,.18,2],atol=1e-10);self.assertGreater(x[5],0)
 def test_invalid_tracking_and_velocity_gap(self):
  frames=[f for f in self.frames if not 1000<=f['elapsed_ms']<2000];x=extract(frames,self.cal,'engineered');self.assertAlmostEqual(x[5],0,places=12)
  with self.assertRaises(ValueError):extract([dict(f,tracking_valid=False) for f in self.frames],self.cal,'native')
 def test_supplemental_48_features(self):
  original=SCHEMA['engineered'][:]
  try:
   SCHEMA['engineered']=original+['frowning','lip_pressing','eye_widening']
   for k in SCHEMA['engineered'][5:]:
    self.cal['profile']['expressions'][k]={'mean':.02,'std':.01}
    for f in self.frames:f['expression_scores'][k]=.2
   self.assertEqual(len(extract(self.frames,self.cal,'engineered')),48)
   self.assertEqual(sum(p.numel() for p in model_for(48).parameters()),965)
  finally:SCHEMA['engineered']=original
 def test_parameter_counts_and_abstention_metrics(self):
  self.assertEqual(sum(p.numel() for p in model_for(30).parameters()),677);self.assertEqual(sum(p.numel() for p in model_for(312).parameters()),5189)
  m=metrics(np.array([0,1,2,3,4]),np.array([-1]*5));self.assertEqual(m['prediction_coverage'],0);self.assertEqual(m['macro_f1'],0)
class Pipeline(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.temp=tempfile.TemporaryDirectory();cls.path=Path(cls.temp.name);cls.dataset=cls.path/'dataset.json'
  subprocess.run(['node',str(ROOT/'training/synthetic-fixture.mjs'),str(cls.dataset)],check=True,capture_output=True)
  cls.meta=preprocess(cls.dataset,cls.path/'processed');cls.data=np.load(cls.path/'processed/data.npz');cls.raw=json.loads(cls.dataset.read_text())
 @classmethod
 def tearDownClass(cls):cls.data.close();cls.temp.cleanup()
 def test_partitions_and_training_only_standardization(self):
  d=self.data;self.assertEqual(d['engineered'].shape,(300,30));self.assertEqual(d['native'].shape,(300,312));self.assertEqual([len(d[k]) for k in ['train','validation','test']],[200,50,50])
  self.assertFalse(set(d['train'])&set(d['test']));self.assertTrue(np.isin(d['blocks'][d['train']],[1,2,3,4]).all())
  for rep in ['engineered','native']:np.testing.assert_allclose(self.meta['representations'][rep]['mean'],d[rep+'_raw'][d['train']].mean(0));np.testing.assert_allclose(d[rep][d['train']].mean(0),0,atol=1e-10)
 def test_validation_rejects_bad_channels_and_labels(self):
  import copy
  bad=copy.deepcopy(self.raw);del bad['trials'][0]['frames'][0]['blendshapes']['jawOpen']
  with self.assertRaises(ValueError):validate(bad)
 def test_training_reproducibility(self):
  d=self.data;x=d['engineered'];y=d['y'];tr,va=d['train'],d['validation'];a,_,_=fit_nn(x[tr],y[tr],x[va],y[va],42,2);b,_,_=fit_nn(x[tr],y[tr],x[va],y[va],42,2);np.testing.assert_array_equal(probabilities(a,x[va]),probabilities(b,x[va]))
 def test_js_feature_agreement(self):
  # A deterministic valid zero-weight model also exercises model loading and softmax.
  t=self.raw['trials'][0];cal=self.raw['calibrations'][t['calibration_key']]
  for rep,dim in [('engineered',30),('native',312)]:
   model={'format':'unspoken.emotion_model','schema_version':1,'representation':rep,'architecture':[dim,16,8,5],'classes':SCHEMA['classes'],'feature_config':SCHEMA['features'],'normalization':{'feature_names':feature_names(rep),'mean':[0]*dim,'scale':[1]*dim},'policy':{'threshold':.4,'margin':.1},'layers':[{'weights':np.zeros((b,a)).tolist(),'biases':[0]*b,'activation':'relu' if i<2 else 'linear'} for i,(a,b) in enumerate(zip([dim,16,8],[16,8,5]))]}
   mp=self.path/'model.json';mp.write_text(json.dumps(model));fp=self.path/'fixture.json';fp.write_text(json.dumps({'raw_features':[[0]*dim]}));tp=self.path/'trial.json';tp.write_text(json.dumps({'frames':t['frames'],'calibration':cal}))
   result=json.loads(subprocess.check_output(['node',str(ROOT/'emotion/parity.mjs'),str(mp),str(fp),str(tp)],text=True));np.testing.assert_allclose(result['features'],extract(t['frames'],cal,rep),atol=1e-10);np.testing.assert_allclose(result['probabilities'][0],[.2]*5)

PROCESSED=ROOT/'training/processed-ablation'
class Ablation(unittest.TestCase):
 def test_parameter_counts_for_three_representations(self):
  self.assertEqual([sum(p.numel() for p in model_for(d).parameters()) for d in (48,312,360)],[965,5189,5957])
 def test_add_combined_concatenates_in_order_without_reordering(self):
  from preprocess import add_combined
  rng=np.random.default_rng(0);a={f'{r}{s}':rng.normal(size=(4,n)) for r,n in [('engineered',2),('native',3)] for s in ['','_raw','_event_relative']}
  meta={'representations':{'engineered':{'feature_names':['e1','e2'],'mean':[0,1],'scale':[1,2]},'native':{'feature_names':['n1','n2','n3'],'mean':[3,4,5],'scale':[1,1,1]}}}
  add_combined(a,meta);np.testing.assert_array_equal(a['combined_raw'],np.concatenate([a['engineered_raw'],a['native_raw']],axis=1))
  c=meta['representations']['combined'];self.assertEqual(c['feature_names'],['engineered:e1','engineered:e2','native:n1','native:n2','native:n3']);self.assertEqual(c['mean'],[0,1,3,4,5])
 def test_history_records_train_macro_f1_for_curves(self):
  rng=np.random.default_rng(1);x=rng.normal(size=(40,6));y=np.repeat(np.arange(5),8)
  _,h,_=fit_nn(x,y,x,y,3,2);self.assertTrue(all({'train_macro_f1','validation_macro_f1','train_loss','validation_loss'}<=set(r) for r in h))
 @unittest.skipUnless((PROCESSED/'data.npz').exists(),'processed-ablation is generated locally from the participant dataset (not committed)')
 def test_real_processed_ablation_contract(self):
  d=np.load(PROCESSED/'data.npz');meta=json.loads((PROCESSED/'metadata.json').read_text())
  self.assertEqual([d[k].shape for k in ['engineered','native','combined']],[(300,48),(300,312),(300,360)]);self.assertEqual(len(meta['excluded_trials']),11)
  for k in ['engineered','native','combined']:self.assertTrue(np.isfinite(d[k]).all())
  np.testing.assert_array_equal(d['combined_raw'],np.concatenate([d['engineered_raw'],d['native_raw']],axis=1))
  self.assertEqual([len(d[k]) for k in ['train','validation','test']],[200,50,50]);self.assertEqual(len(set(meta['trial_ids'])),300)
  self.assertFalse(set(meta['trial_ids'])&{r['trial_id'] for r in meta['excluded_trials']})
  for rep in ['engineered','native','combined']:np.testing.assert_allclose(d[rep][d['train']].mean(0),0,atol=1e-9)

class Device(unittest.TestCase):
 def tearDown(self):T.set_device('cpu')
 @unittest.skipIf(torch.cuda.is_available(),'only meaningful when CUDA is unavailable')
 def test_cuda_request_fails_loudly_without_cuda(self):
  with self.assertRaisesRegex(RuntimeError,'torch.cuda.is_available'):T.set_device('cuda')
  self.assertEqual(T.DEVICE.type,'cpu','must not silently change device')
 @unittest.skipUnless(torch.cuda.is_available(),'GPU test: runs in training/.venv-gpu (CUDA build); CPU-only env cannot run it')
 def test_cuda_training_keeps_model_and_batches_on_gpu(self):
  T.set_device('cuda');rng=np.random.default_rng(2);x=rng.normal(size=(60,8));y=np.repeat(np.arange(5),12)
  m,h,_=fit_nn(x,y,x,y,5,2);self.assertEqual(next(m.parameters()).device.type,'cuda');p=probabilities(m,x);self.assertIsInstance(p,np.ndarray);np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
  self.assertGreater(T.latency(lambda z:probabilities(m,z),x),0);self.assertEqual(T.describe_device()['device'],'cuda')
 def test_cpu_default_unchanged(self):
  T.set_device('cpu');x=np.random.default_rng(3).normal(size=(40,6));y=np.repeat(np.arange(5),8);m,_,_=fit_nn(x,y,x,y,1,1);self.assertEqual(next(m.parameters()).device.type,'cpu')
if __name__=='__main__':unittest.main()
