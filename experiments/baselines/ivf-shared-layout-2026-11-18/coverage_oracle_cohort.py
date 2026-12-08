"""Read-only, remote-only candidate cohort coverage; never fit a layout."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys'), 'remote cloudsys CPU only'
p=argparse.ArgumentParser()
p.add_argument('--train',type=Path,required=True)
p.add_argument('--test',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--policy',required=True,help='Verified common producer/codebook/nprobe/R contract')
p.add_argument('--oracle-trace',type=Path,help='Separate CPU oracle cohort; never mixed into GPU train overlap')
p.add_argument('--vectors',type=int,default=10000000)
a=p.parse_args()
assert not a.output.exists()
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while block:=f.read(8*1024*1024):h.update(block)
 return h.hexdigest()
def load(path):
 z=np.load(path);ids=z['ids'];assert ids.ndim==2 and ids.min()>=0 and ids.max()<a.vectors
 # Frequency means number of queries containing a record, not duplicate slots.
 ordered=np.sort(ids,axis=1);assert np.all(ordered[:,1:]!=ordered[:,:-1])
 return ids
def stats(ids):
 counts=np.bincount(ids.ravel(),minlength=a.vectors)
 values,frequency=np.unique(counts[counts>0],return_counts=True)
 return counts,dict(queries=len(ids),width=ids.shape[1],incidences=int(ids.size),unique_vectors=int(np.count_nonzero(counts)),unique_fraction_of_corpus=float(np.count_nonzero(counts)/a.vectors),query_frequency_histogram={str(int(k)):int(v) for k,v in zip(values,frequency)},singleton_incidence_fraction=float(np.count_nonzero(counts==1)/ids.size))
paths=[a.train,a.test]+([a.oracle_trace] if a.oracle_trace else [])
inputs={str(x):dict(sha256=sha(x),bytes=x.stat().st_size) for x in paths}
tr=load(a.train);te=load(a.test)
assert len(tr)==32768 and len(te)==1024 and tr.shape[1]==te.shape[1]
ct,st=stats(tr);ce,se=stats(te)
subset_ids=np.random.default_rng(20261122).choice(len(tr),1024,replace=False)
cs,ss=stats(tr[subset_ids])
def overlap(counts):
 return dict(test_incidence_fraction_seen_in_train=float(np.mean(counts[te]>0)),test_unique_fraction_seen_in_train=float(np.count_nonzero((ce>0)&(counts>0))/np.count_nonzero(ce)),test_incidence_fraction_unseen_in_train=float(np.mean(counts[te]==0)))
result=dict(complete=True,host=socket.gethostname(),source_sha256=sha(Path(__file__)),policy=a.policy,inputs=inputs,train=st,test=se,size_matched_train_subset=ss,subset_seed=20261122,subset_row_indices_sha256=hashlib.sha256(subset_ids.astype('<i8').tobytes()).hexdigest(),full_train_overlap=overlap(ct),subset_train_overlap=overlap(cs),scope='Existing matched-policy candidate traces only; empirical finite-cohort coverage, not layout fitting or population generalization proof')
if a.oracle_trace:
 oi=load(a.oracle_trace);assert len(oi)==1024 and oi.shape[1]==te.shape[1]
 _,oracle_stats=stats(oi)
 result['separate_cpu_oracle_cohort']=dict(statistics=oracle_stats,scope='Standalone finite CPU test objective coverage only; different candidate producer from GPU train/test; no mixed-policy overlap or population inference')
assert inputs=={str(x):dict(sha256=sha(x),bytes=x.stat().st_size) for x in paths}
tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.output)
print(json.dumps(result),flush=True)
