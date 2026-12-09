"""Remote-only postfreeze membership, grouping, quota and three-cohort audit."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,sys,subprocess,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/bank_leave1024_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=json.loads((D/'map_frozen.json').read_text());assert f['complete'] is True
m=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==f['manifest_sha256']
assert sha(R/'run_bank_leave1024.py')==m['source_sha256']
for p,h in m['input_hashes'].items():assert sha(p)==h
base=R/'t2i/base_pca_control/base_local_pca.npy';newpath=D/'PCA_leave1024_trainedbank.npy'
assert sha(base)=='f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23'
assert sha(newpath)==f['map_sha256'] and sha(newpath.with_suffix('.json'))==f['mapper_report_sha256']
z=np.load(R/'t2i/gpu_t2i_train_p256_r1024.npz');ids=z['ids'];qid=z['query_ids'];assert len(np.unique(qid))==32768
hold=np.random.default_rng(20261123).choice(32768,1024,replace=False)
fit=np.setdiff1d(np.arange(32768),hold);ref=np.random.default_rng(20261124).choice(fit,1024,replace=False)
assert not np.intersect1d(qid[fit],qid[hold]).size
for name,rows in [('fit31744',fit),('holdout1024',hold),('fit_reference1024',ref)]:
 t=m['traces'][name];assert t['row_indices']==rows.tolist() and sha(t['path'])==t['sha256']
 zz=np.load(t['path']);assert np.array_equal(zz['ids'],ids[rows]) and np.array_equal(zz['query_ids'],qid[rows]) and np.array_equal(zz['source_rows'],rows)
old=np.load(base);new=np.load(newpath);assert old.shape==new.shape==(10000000,) and old.dtype==new.dtype==np.int32
for x in [old,new]:assert x.min()==0 and x.max()==1999999 and np.all(np.bincount(x,minlength=2000000)==5)
order=np.argsort(old,kind='stable').reshape(2000000,5);physical=new[order[:,0]]
assert np.array_equal(np.sort(physical),np.arange(2000000)) and np.all(new[order]==physical[:,None])
touched=np.zeros(2000000,dtype=bool)
for lo in range(0,len(fit),128):touched[old[ids[fit[lo:lo+128]]].ravel()]=True
assert np.array_equal(physical[~touched],np.flatnonzero(~touched))
assert np.array_equal(np.bincount(physical[touched]%256,minlength=256),np.bincount(np.flatnonzero(touched)%256,minlength=256))
E=R/'baseline/evaluate_batches.py';L=R/'baseline/legacy_simulate.py'
assert sha(E)=='aef807a52022e39ff45c5faad18bf73f2efd5120b16889ba855ec02e450f74fd' and sha(L)=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
public=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz';assert sha(public)=='b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'
cohorts={'heldout':Path(m['traces']['holdout1024']['path']),'fit_reference':Path(m['traces']['fit_reference1024']['path']),'old_public':public}
O=D/'independent_audit';assert not O.exists();O.mkdir();stats={};comparisons={};request_hashes={};start=time.monotonic()
for cohort,trace in cohorts.items():
 stats[cohort]={};arrays={};pages={};request_hashes[cohort]={}
 for name,path,layout in [('stripe',base,old),('trained',newpath,new)]:
  out=O/(cohort+'_'+name+'.json');subprocess.run([sys.executable,str(E),'--candidates',str(trace),'--layout',str(path),'--batch','1','--output',str(out)],check=True)
  x=json.loads(out.read_text());assert x['candidate_sha256']==sha(trace) and x['layout_sha256']==sha(path) and len(x['rows'])==1024
  stats[cohort][name]={k:x['means'][k] for k in ['pages','service_us','max_bank','lb_us']}
  arrays[name]=np.array([r['service_us'] for r in x['rows']]);pages[name]=[r['pages'] for r in x['rows']]
  hh=hashlib.sha256()
  for row in np.load(trace)['ids']:
   q=dict.fromkeys(map(int,layout[row]));hh.update(np.asarray([len(q),*q.keys()],dtype='<u4').tobytes())
  request_hashes[cohort][name]=hh.hexdigest()
 assert pages['stripe']==pages['trained']
 delta=arrays['stripe']-arrays['trained'];mean=float(delta.mean());err=float(1.96*delta.std(ddof=1)/np.sqrt(1024))
 comparisons[cohort]=dict(meaning='stripe minus trained, positive favors training',mean_saving_us=mean,relative_saving_percent=100*mean/float(arrays['stripe'].mean()),descriptive_normal95=[mean-err,mean+err])
for p,h in m['input_hashes'].items():assert sha(p)==h
assert sha(newpath)==f['map_sha256'] and sha(D/'manifest.json')==f['manifest_sha256']
result=dict(complete=True,source_sha256=sha(__file__),manifest_sha256=f['manifest_sha256'],map_sha256=f['map_sha256'],checks=dict(exact_membership=True,query_id_disjoint=True,query_free_initial=True,whole_page_permutation=True,all_groupings_preserved=True,untouched_slots_fixed=True,touched_bank_quotas=True,cohort_page_counts_identical=True),means=stats,comparisons=comparisons,ordered_request_sha256=request_hashes,elapsed_seconds=time.monotonic()-start,scope='One predeclared bank fit. Heldout excluded from fitting; fit_reference is training data; public cohort was previously exposed. Compare stripe-to-trained within each cohort, not cohort cost levels as causal evidence. Cold all-ready HBF model, not hardware/E2E; no7952.')
with (O/'summary.json').open('x') as out:json.dump(result,out,indent=2)
print(json.dumps(result,indent=2),flush=True)
