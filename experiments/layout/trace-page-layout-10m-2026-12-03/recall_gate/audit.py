import os,sys,json,hashlib,time,platform,subprocess
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_recall_gate_20261203");P=Path("/home/kec23008/trace-page-layout-10m-2026-12-03");t=time.monotonic();m=json.loads((P/'inputs.json').read_text());expected=json.loads((P/'independent_gt.json').read_text())['base_first10M_sha256'];h=hashlib.sha256()
with open(m['base'],'rb') as f:
 remaining=10000000*m['D']*4
 while remaining:
  b=f.read(min(16<<20,remaining));assert b;remaining-=len(b);h.update(b)
assert h.hexdigest()==expected
graph_hash=hashlib.sha256()
with open(m['graph'],'rb') as f:
 while block:=f.read(16<<20):graph_hash.update(block)
assert graph_hash.hexdigest()==m['graph_sha256']
files=[];maxcache=0
for p in sorted(D.glob('eval_*_L*.npz')):
 z=np.load(p);a=z['answers'];s=z['stats'];assert np.isfinite(s).all() and (s>=0).all();assert (a<10000000).all();assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0);assert np.all(s[:,5]==s[:,0]*4096);assert np.isin(3*s[:,0]-s[:,2],[0,2]).all();maxcache=max(maxcache,float(s[:,5].max()));files.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),queries=len(a)))
assert len(files)==96
try:
 gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
except Exception as e:gpus=str(e)
out=dict(pass_=True,graph_sha256=graph_hash.hexdigest(),base_sha256=h.hexdigest(),files=files,max_logical_cache_bytes=maxcache,seconds=time.monotonic()-t,python=sys.version,numpy=np.__version__,host=platform.node(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],gpu_snapshot=gpus,artifact_directory_bytes=sum(p.stat().st_size for p in D.iterdir() if p.is_file()))
(D/'audit.json').write_text(json.dumps(out,indent=2));print('AUDIT_PASS',len(files),maxcache)

base=np.load(P/'budget_optimizer/base_stats.npz')['stats'];tails={}
for arm in ['old','reserved']:
 z=np.load(D/f'train_{arm}.npz');delta=z['stats']-base;hits=z['delta_hits'];ix=np.argsort(-delta[:,1],kind='stable')[:10]
 tails[arm]=dict(max_round_increase=float(delta[:,1].max()),max_round_decrease=float(delta[:,1].min()),p95_rounds_before=float(np.quantile(base[:,1],.95)),p95_rounds_after=float(np.quantile(z['stats'][:,1],.95)),worst_round_queries=[dict(query=int(i),before_rounds=float(base[i,1]),after_rounds=float(z['stats'][i,1]),delta_pages=float(delta[i,0]),delta_hits=int(hits[i])) for i in ix],max_hit_loss=int(-hits.min()),max_hit_gain=int(hits.max()))
(D/'training_tail.json').write_text(json.dumps(tails,indent=2))

# Independently audit the final training quality extremes, not only initial examples.
chosen=[]
for arm in ['old','reserved']:
 hh=np.load(D/f'train_{arm}.npz')['delta_hits']
 for qi in [int(hh.argmax()),int(hh.argmin())]:
  if hh[qi]!=0 and qi not in chosen:chosen.append(qi)
z=np.load(D/'training_gt_cache.npz');cache={int(i):a for i,a in zip(z['query_ids'],z['ids'])};queries=np.load(P/'train.npy',mmap_mode='r')[chosen].astype('f8');xb=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:10000000];count=len(chosen);ad=np.full((count,10),-np.inf);ai=np.full((count,10),-1,'i8');tt=time.monotonic()
for lo in range(0,len(xb),100000):
 scores=queries@np.asarray(xb[lo:lo+100000]).astype('f8').T;pick=np.argpartition(-scores,9,axis=1)[:,:10];dd=np.concatenate([ad,np.take_along_axis(scores,pick,1)],1);ii=np.concatenate([ai,pick+lo],1);ind=np.argsort(-dd,axis=1,kind='stable')[:,:10];ad=np.take_along_axis(dd,ind,1);ai=np.take_along_axis(ii,ind,1)
overlap=[len(set(a)&set(cache[i])) for i,a in zip(chosen,ai)];assert overlap==[10]*count
(D/'final_training_gt_audit.json').write_text(json.dumps(dict(queries=chosen,FP64_top10_overlap=overlap,seconds=time.monotonic()-tt),indent=2));print('FINAL_TRAINING_GT_AUDIT_PASS',chosen)

paths=list(D.glob('*.py'))+list(D.glob('layout_*.npz'))+[D/'PROTOCOL.md',P/'runner.py',P/'engine.so',P/'budget_optimizer/engine_collect.so',P/'inputs.json',P/'train.npy',P/'layout_train_paths.npz',P/'layout_graph_bnp.npz',P/'budget_optimizer/ranked_candidates.npz']
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2))
