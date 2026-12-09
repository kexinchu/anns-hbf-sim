"""Remote CPU-only train/calibration; no test candidate or quality access."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse,json,hashlib,socket,time,resource,signal
from pathlib import Path
import numpy as np
import lightgbm as lgb
from adaptive_r_policy import fit,calibrate,KS,PARAMS,ROUNDS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);a=ap.parse_args();fp=Path(a.freeze);F=json.loads(fp.read_text());fh=sha(fp)
 assert F['authorized_fit'] and F['phase']=='development'
 assert 0<F['wall_seconds']<=120
 signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('fit wall cap')))
 signal.alarm(F['wall_seconds'])
 required_sources={'fit_adaptive_r_policy.py','adaptive_r_policy.py','policy_runtime.py','strong_policy_routed_features.py','strong_policy_features.py'}
 assert required_sources<=set(F['sources'])
 from lightgbm.basic import _LIB
 assert _LIB._name in F['inputs']
 gf=Path(F['gpu_complete']).parent
 assert {F['membership'],F['quality_complete'],F['gpu_complete'],str(gf/'features.npz'),str(gf/'rows.jsonl'),F['feature_complete'],F['feature_path']}<=set(F['inputs'])
 resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2)
 root=Path(__file__).parent
 for p,h in F['inputs'].items():assert sha(p)==h
 for p,h in F['sources'].items():assert sha(root/p)==h
 m=json.loads(Path(F['membership']).read_text());ids=m['train_ids']+m['calibration_ids'];assert len(ids)==384
 quality=json.loads(Path(F['quality_complete']).read_text());gpu=json.loads(Path(F['gpu_complete']).read_text());assert quality['complete'] and gpu['complete']
 assert quality['query_ids']==gpu['query_ids']==ids
 gf=Path(F['gpu_complete']).parent;assert sha(gf/'features.npz')==gpu['features_sha256'] and sha(gf/'rows.jsonl')==gpu['rows_sha256']
 fc=json.loads(Path(F['feature_complete']).read_text());assert fc['complete'] and fc['query_ids']==ids and fc['unchanged_columns_exact'] and sha(F['feature_path'])==fc['features_sha256']
 z=np.load(F['feature_path']);assert z['query_ids'].tolist()==ids;X=z['X'];assert X.shape==(384,143)
 qmap={(r['qid'],r['R']):r for r in quality['rows']};rows=[json.loads(s) for s in (gf/'rows.jsonl').read_text().splitlines()]
 H=np.array([[qmap[q,int(k)]['hits'] for k in KS] for q in ids]);cost=np.empty((384,3))
 feature=np.empty((384,3))
 for j,q in enumerate(ids):
  for i,k in enumerate(KS):
   r=[v for v in rows if v['qid']==q and v['R']==int(k)];assert len(r)==3 and {v['repeat'] for v in r}=={0,1,2}
   cost[j,i]=np.median([v['wall_us'] for v in r])+qmap[q,int(k)]['hbf_service_us'];feature[j,i]=np.median([v['feature_us'] for v in r])
 D=Path(F['output']);assert not D.exists();D.mkdir();models=fit(X[:256],H[:256]);policies=calibrate(models,X[256:],H[256:],cost[256:])
 models['budget'].save_model(str(D/'budget.txt'))
 for i,model in enumerate(models['confidence']):model.save_model(str(D/f'confidence{i}.txt'))
 # Serving inference charge, serial single-query, startup excluded. No test rows.
 from policy_runtime import Policy,FastSingleRow
 parity=[]
 for model in [models['budget']]+models['confidence']:
  fast=FastSingleRow(model);reference=model.predict(X,num_threads=1)
  actual=np.array([fast.predict(x) for x in X]);assert np.array_equal(actual,reference)
  parity.append(dict(rows=len(X),exact=True));fast.close()
 timings={}
 for name,p in policies.items():
  if not p['qualified']:continue
  policy=Policy(name,p,models);samples=[]
  for x in X[256:]:
   policy.predict(x[:128],x[128:139],x[139:142],x[142])
   t=time.perf_counter_ns();policy.predict(x[:128],x[128:139],x[139:142],x[142]);samples.append((time.perf_counter_ns()-t)/1000)
  timings[name]=dict(mean_us=float(np.mean(samples)),median_us=float(np.median(samples)),samples_us=samples)
 for p,h in F['inputs'].items():assert sha(p)==h
 for p,h in F['sources'].items():assert sha(root/p)==h
 assert sha(fp)==fh
 out=dict(complete=True,test_used_for_selection=False,freeze_sha256=fh,lightgbm_version=lgb.__version__,policies=policies,
  library_sha256={_LIB._name:sha(_LIB._name)},model_sha256={p.name:sha(p) for p in D.glob('*.txt')},source_sha256=F['sources'],censored_train=models['censored_train'],
  parameters=PARAMS,rounds=ROUNDS,fast_capi_parity=parity,inference_backend="LightGBM4.6 cached single-row C API with Python feature/decision wrapper",inference_calibration=timings,legacy_recomputed_geometry_feature_diagnostic_mean_us=float(feature[256:].mean()),
  selection_cost_scope='Producer+modeledHBF for selecting R within each policy; separately measured feature/inference added for reporting, never free. No E2E claim.')
 (D/'policy_frozen.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(complete=True,output=str(D),policy_sha256=sha(D/'policy_frozen.json'))))
if __name__=='__main__':main()
