"""Frozen matched optimizer control; cloudsys CPU only, one run per arm."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,socket,subprocess,sys,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/matched_optimizer_control_v1'
assert not D.exists(),'immutable fresh run required';D.mkdir()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def write(name,obj):
 p=D/name;assert not p.exists();tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
source=R/'baseline/shared_oracle_swaps.py';initial=R/'t2i/base_pca_control/base_local_pca_trainedbank.npy'
train=R/'t2i/gpu_t2i_train_p256_r1024.npz';test=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz'
expected={source:'19c3ba6ce2e805cc2cd1b5f03f8bd4fd76a63cac60e3538bcae00400371f91f8',initial:'813babd98779d10050940980b9748c5629dd2147af7be2be08a9dc832358c966',train:'e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033',test:'b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'}
def check():
 for p,h in expected.items():assert sha(p)==h,(p,'input/source changed')
 assert sha(__file__)==wrapper_sha
wrapper_sha=sha(__file__);check()
tz=np.load(train);allids=tz['ids'];assert allids.shape==(32768,1024)
membership=np.random.default_rng(20261122).choice(32768,1024,replace=False)
assert hashlib.sha256(membership.astype('<i8').tobytes()).hexdigest()=='809908c0e07f4073e74b511eadafc995fd6d47286514bf979260354f0075b755'
trainids=allids[membership];testids=np.load(test)['ids'];assert testids.shape==(1024,1024)
np.savez_compressed(D/'train1024.npz',ids=trainids,source_row_indices=membership,query_ids=tz['query_ids'][membership])
for ids in (trainids,testids):
 assert ids.min()>=0 and ids.max()<10000000
 s=np.sort(ids,axis=1);assert np.all(s[:,1:]!=s[:,:-1])
page=np.load(initial);assert page.shape==(10000000,) and np.all(np.bincount(page,minlength=2000000)==5)
manifest=dict(status='frozen_before_fitting',pid=os.getpid(),host=socket.gethostname(),created_unix=time.time(),wrapper_sha256=wrapper_sha,optimizer_sha256=sha(source),input_sha256={str(p):h for p,h in expected.items()},training_subset_sha256=sha(D/'train1024.npz'),training_source_row_indices=membership.tolist(),training_query_ids=tz['query_ids'][membership].tolist(),test_membership='existing frozen1024 row order; GPU test file has no query_ids',parameters=dict(width=1024,capacity=5,record_bytes=800,iterations=2000000,seed=3819),policy='same native GPU batch128 IVF4096PQ40 IP p256R1024',initial='same frozen base-only PCA physical map with existing train-only bank permutation; no bank refitting',arms=dict(T='fits fixed training1024 only; historical optimizer JSON test-informed label is incorrect for this arm and retained verbatim',O='deliberate test-informed empirical witness, not optimum'),order='T fit and freeze before O fit; no restarts or variant selection',scope='previously evaluated cohorts; not fresh independent qualification')
write('manifest.json',manifest);print('FROZEN',os.getpid(),str(D),flush=True)
outputs={}
for arm,trace in (('T',D/'train1024.npz'),('O',test)):
 check();out=D/(arm+'.npy');assert not out.exists()
 command=[sys.executable,str(source),'--trace',str(trace),'--initial',str(initial),'--output',str(out),'--width','1024','--capacity','5','--record-bytes','800','--iterations','2000000','--seed','3819']
 start=time.time()
 with (D/(arm+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
 check();assert sha(D/'train1024.npz')==manifest['training_subset_sha256']
 m=np.load(out);assert m.shape==(10000000,) and np.all(np.bincount(m,minlength=2000000)==5)
 report=json.loads(out.with_suffix('.json').read_text());fitids=trainids if arm=='T' else testids
 fit=np.array([len(np.unique(m[x])) for x in fitids],dtype='i4')
 assert float(fit.mean())==report['final_mean_pages']
 freeze=dict(arm=arm,output_sha256=sha(out),original_optimizer_json_sha256=sha(out.with_suffix('.json')),fit_trace_sha256=sha(trace),completed_unix=time.time(),elapsed_seconds=time.time()-start,fit_mean_pages=float(fit.mean()),accepted=report['accepted'],correct_label=manifest['arms'][arm],test_evaluation_read=False if arm=='T' else 'test cohort deliberately used by oracle fit')
 write(arm+'_frozen.json',freeze);outputs[arm]=freeze;print('FROZEN_ARM',json.dumps(freeze),flush=True)
del allids,tz,page,m
arrays={};summary={}
for name,path in (('initial',initial),('T',D/'T.npy'),('O',D/'O.npy')):
 m=np.load(path)
 for cohort,ids in (('train1024',trainids),('test1024',testids)):
  values=np.array([len(np.unique(m[x])) for x in ids],dtype='i4');arrays[name+'_'+cohort]=values
  summary[name+'_'+cohort]=dict(mean=float(values.mean()),p95=float(np.quantile(values,.95)),p99=float(np.quantile(values,.99)))
def paired(a,b):
 v=arrays[a+'_test1024'].astype('f8')-arrays[b+'_test1024'];mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(len(v)))
 return dict(meaning=a+' minus '+b+' test pages',mean=mean,paired_normal95=[mean-1.96*se,mean+1.96*se],positive=int(np.sum(v>0)),negative=int(np.sum(v<0)),equal=int(np.sum(v==0)))
np.savez_compressed(D/'page_counts.npz',**arrays)
check()
for arm in outputs:assert sha(D/(arm+'.npy'))==outputs[arm]['output_sha256']
write('summary.json',dict(complete=True,manifest_sha256=sha(D/'manifest.json'),source_sha256=wrapper_sha,outputs=outputs,page_counts_sha256=sha(D/'page_counts.npz'),statistics=summary,paired_test=[paired('initial','T'),paired('initial','O'),paired('T','O')],secondary_latency='not run; requires verified existing frozen evaluator entrypoint',scope=manifest['scope']))
print('COMPLETE',str(D/'summary.json'),flush=True)
