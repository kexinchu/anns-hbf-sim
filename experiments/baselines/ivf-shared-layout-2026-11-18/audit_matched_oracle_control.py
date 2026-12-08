"""Independent postterminal checks and frozen fullpage replay; cloud CPU only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket,json,hashlib,sys,subprocess,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/matched_optimizer_control_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=json.loads((D/'summary.json').read_text());assert s['complete']
m=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==s['manifest_sha256']
for p,h in m['input_sha256'].items():assert sha(p)==h
assert sha(R/'run_matched_oracle_control.py')==m['wrapper_sha256']==s['source_sha256']
assert m['parameters']==dict(width=1024,capacity=5,record_bytes=800,iterations=2000000,seed=3819)
train=R/'t2i/gpu_t2i_train_p256_r1024.npz';test=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz';initial=R/'t2i/base_pca_control/base_local_pca_trainedbank.npy'
z=np.load(train);sub=np.load(D/'train1024.npz');idx=np.random.default_rng(20261122).choice(32768,1024,replace=False)
assert np.array_equal(idx,sub['source_row_indices']) and np.array_equal(idx,m['training_source_row_indices'])
assert np.array_equal(sub['ids'],z['ids'][idx]) and np.array_equal(sub['query_ids'],z['query_ids'][idx])
assert sha(D/'train1024.npz')==m['training_subset_sha256']
pc=np.load(D/'page_counts.npz');assert sha(D/'page_counts.npz')==s['page_counts_sha256']
freezes={a:json.loads((D/f'{a}_frozen.json').read_text()) for a in ['T','O']}
assert freezes['T']['completed_unix']<freezes['O']['completed_unix']
E=R/'baseline/evaluate_batches.py';L=R/'baseline/legacy_simulate.py'
assert sha(E)=='aef807a52022e39ff45c5faad18bf73f2efd5120b16889ba855ec02e450f74fd'
assert sha(L)=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
O=D/'independent_audit';O.mkdir(exist_ok=False);start=time.monotonic();checks={};lat={}
for name,path in [('initial',initial),('T',D/'T.npy'),('O',D/'O.npy')]:
 page=np.load(path);assert page.shape==(10000000,) and page.dtype==np.int32
 assert page.min()==0 and page.max()==1999999 and np.all(np.bincount(page,minlength=2000000)==5)
 if name!='initial':
  f=freezes[name];assert sha(path)==f['output_sha256']==s['outputs'][name]['output_sha256']
  assert sha(path.with_suffix('.json'))==f['original_optimizer_json_sha256']
 for cohort,trace in [('train1024',D/'train1024.npz'),('test1024',test)]:
  ids=np.load(trace)['ids'];assert ids.shape==(1024,1024)
  # Independent sorting-based page distinct counts, versus optimizer bitsets.
  pages=np.sort(page[ids],axis=1);v=1+np.count_nonzero(pages[:,1:]!=pages[:,:-1],axis=1)
  key=name+'_'+cohort;assert np.array_equal(v,pc[key]);assert float(v.mean())==s['statistics'][key]['mean']
  checks[key]=dict(mean_pages=float(v.mean()),page_counts_sha256=hashlib.sha256(v.astype('<i8').tobytes()).hexdigest())
  dest=O/(key+'_hbf.json')
  subprocess.run([sys.executable,str(E),'--candidates',str(trace),'--layout',str(path),'--batch','1','--output',str(dest)],check=True)
  result=json.loads(dest.read_text());assert result['layout_sha256']==sha(path) and result['candidate_sha256']==sha(trace)
  assert np.array_equal(v,[r['pages'] for r in result['rows']]);lat[key]=np.array([r['service_us'] for r in result['rows']])
assert float(lat['initial_test1024'].mean())==20.375354166666664
paired=[]
for cohort in ['train1024','test1024']:
 for a,b in [('initial','T'),('initial','O'),('T','O')]:
  diff=lat[a+'_'+cohort]-lat[b+'_'+cohort];mean=float(diff.mean());err=float(1.96*diff.std(ddof=1)/np.sqrt(1024))
  paired.append(dict(cohort=cohort,meaning=a+' minus '+b+' service_us',mean_us=mean,normal95=[mean-err,mean+err],positive=int((diff>0).sum()),negative=int((diff<0).sum()),equal=int((diff==0).sum())))
for p,h in m['input_sha256'].items():assert sha(p)==h
result=dict(complete=True,source_sha256=sha(__file__),manifest_sha256=sha(D/'manifest.json'),optimizer_summary_sha256=sha(D/'summary.json'),checks=checks,latency_means_us={k:float(v.mean()) for k,v in lat.items()},paired=paired,elapsed_s=time.monotonic()-start,scope='Independent sorting page objective, exact membership and10Mvector→2Mphysicalpage occupancy; frozen fullpage FIFO bank=page%256 channel=bank%16, no bankrefit. Same all-ready candidate order, tR2.72,channels16,slots2,outstanding32,24000B/us. Modeled service only, deliberate oracle test fit, no global optimum/deployable/fresh qualification.')
(O/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
