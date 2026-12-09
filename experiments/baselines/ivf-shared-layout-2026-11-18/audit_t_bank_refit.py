"""Independent whole-page permutation audit and frozen batch128 test replay."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket,hashlib,json,sys,subprocess,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/t_bank_refit_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=json.loads((D/'complete.json').read_text());assert c['complete'];m=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==c['manifest_sha256']
for p,h in m['input_hashes'].items():assert sha(p)==h
assert sha(R/'run_t_bank_refit_control.py')==m['source_sha256']
newpath=D/'T_trainedbank.npy';assert sha(newpath)==c['output_sha256'];assert sha(newpath.with_suffix('.json'))==c['mapper_report_sha256']
old=np.load(R/'t2i/matched_optimizer_control_v1/T.npy');new=np.load(newpath)
assert old.shape==new.shape==(10000000,) and old.dtype==new.dtype==np.int32
for x in [old,new]:assert x.min()==0 and x.max()==1999999 and np.all(np.bincount(x,minlength=2000000)==5)
# Recover a deterministic old-page to new-physical-page map using one member;
# every other member must agree, proving no regrouping or partial-page moves.
order=np.argsort(old,kind='stable').reshape(2000000,5);physical=new[order[:,0]]
assert np.array_equal(np.sort(physical),np.arange(2000000))
assert np.all(new[order]==physical[:,None])
train=np.load(R/'t2i/gpu_t2i_train_p256_r1024.npz')['ids'];touched=np.zeros(2000000,dtype=bool)
for lo in range(0,len(train),128):touched[old[train[lo:lo+128]].ravel()]=True
assert np.array_equal(physical[~touched],np.flatnonzero(~touched))
oldquota=np.bincount(np.flatnonzero(touched)%256,minlength=256);newquota=np.bincount(physical[touched]%256,minlength=256);assert np.array_equal(oldquota,newquota)
out=D/'independent_audit';out.mkdir(exist_ok=False);start=time.monotonic()
trace=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz';assert sha(trace)=='b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'
maps={'PCA':(R/'t2i/base_pca_control/base_local_pca_trainedbank.npy','813babd98779d10050940980b9748c5629dd2147af7be2be08a9dc832358c966'),'SET':(R/'t2i/hyperpage_layouts/set_train32768_frozen_trainedbank.npy','4075e7d246c27a85983fed79cf15f025c5841a48a930f117f546ec21fc0a9e17'),'metric':(R/'t2i/bank_frozen_layouts/query_metric_trainedbank.npy','c2a1653e96cc9f100bcf8b5965734beee2d186e93a976d698f8bfa1395b9a356'),'Told':(R/'t2i/matched_optimizer_control_v1/T.npy','943815119e35e6f88f4ca6e4cef7ac047342b84a6eabfad4dd9e11454cd170be'),'Trefit':(newpath,c['output_sha256'])}
E=R/'baseline/evaluate_batches.py';L=R/'baseline/legacy_simulate.py'
assert sha(E)=='aef807a52022e39ff45c5faad18bf73f2efd5120b16889ba855ec02e450f74fd';assert sha(L)=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
stats={};values={};pages={}
for name,(path,h) in maps.items():
 assert sha(path)==h
 dest=out/(name+'_test_hbf.json');subprocess.run([sys.executable,str(E),'--candidates',str(trace),'--layout',str(path),'--batch','1','--output',str(dest)],check=True)
 x=json.loads(dest.read_text());assert x['candidate_sha256']==sha(trace) and x['layout_sha256']==h
 stats[name]=x['means'];values[name]=np.array([r['service_us'] for r in x['rows']]);pages[name]=np.array([r['pages'] for r in x['rows']])
assert np.array_equal(pages['Told'],pages['Trefit'])
comparisons={}
for name in ['PCA','SET','metric','Told']:
 d=values[name]-values['Trefit'];mean=float(d.mean());e=float(1.96*d.std(ddof=1)/np.sqrt(len(d)))
 comparisons[name]=dict(meaning=name+' minus Trefit service_us',mean_saving_us=mean,normal95=[mean-e,mean+e],relative_to_reference_percent=100*mean/float(values[name].mean()))
for p,h in m['input_hashes'].items():assert sha(p)==h
result=dict(complete=True,source_sha256=sha(__file__),manifest_sha256=sha(D/'manifest.json'),output_sha256=c['output_sha256'],trace_sha256=sha(trace),checks=dict(occupancy5=True,whole_page_permutation=True,all_vector_groupings_preserved=True,untouched_slots_fixed=True,exact_touched_bank_quotas=True,touched_pages=int(touched.sum()),test_page_counts_exact_equal=True),means=stats,comparisons=comparisons,elapsed_s=time.monotonic()-start,scope='Existing exposed test1024, actual frozen GPUbatch128 candidates, all-ready batch1 cold fullpage HBF model. Ordinary full32768train-only bank refit; no regrouping/testfit/newconfirmation/E2E claim.')
(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
