"""Adversarial GPU/CPU differential: tied distances, duplicate edges, cycles,
visited vertices pruned from beam, and empty-frontier termination.
Uses heap selection and integer CPU distances, independent of CUDA rank merge.
"""
import pathlib,json,heapq,os,subprocess
import numpy as np
import cupy as cp
assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(v.split(',')[0].strip()==os.environ['CUDA_VISIBLE_DEVICES'] for v in apps.splitlines())
source=pathlib.Path(__file__).with_name('resident_fused.cu').read_text();kernel=cp.RawKernel(source,'search',options=('--fmad=false',));kernel.max_dynamic_shared_size_bytes=66048
seeds=[0,250000,500000,750000];active=seeds+list(range(1,81));rng=np.random.default_rng(777)
x=cp.zeros((1000000,128),dtype='float32');g=cp.zeros((1000000,32),dtype='uint32');q=cp.zeros(128,dtype='float32');flags=cp.zeros(1000000,dtype='uint8');out=cp.empty(10,dtype='uint32');tr=cp.zeros(64*650+1,dtype='int32');tt=cp.zeros(325,dtype='uint64');checks=[]
for case in ['ties','cycles','pruned-visited']:
 adjacency={v:rng.choice(active,32,replace=True).tolist() for v in active}
 if case=='cycles':adjacency={v:[*seeds]*8 for v in active}
 distance={v:0 if case=='ties' else int(rng.integers(0,8)) for v in active}
 for v in active:x[v,0]=distance[v];g[v]=cp.asarray(adjacency[v],dtype='uint32')
 for beam in [16,32,64,128,256]:
  seen=set(seeds);done=set();pool={v:distance[v]**2 for v in seeds};expected=[]
  for _ in range(64):
   frontier=[v for _,v in heapq.nsmallest(len(pool),[(d,v) for v,d in pool.items()]) if v not in done][:4]
   if not frontier:break
   new=sorted(set(sum([adjacency[v] for v in frontier],[]))-seen);seen.update(new);done.update(frontier)
   pool.update({v:distance[v]**2 for v in new});best=heapq.nsmallest(beam,[(d,v) for v,d in pool.items()]);pool={v:d for d,v in best}
   expected.append(dict(frontier=frontier,new=new,beam=[v for d,v in best],distances=[d for d,v in best]))
  flags.fill(0);tr.fill(0);tt.fill(0);kernel((1,),(128,),(x,g,q,flags,out,np.int32(beam),np.int32(1),tr,tt),shared_mem=66048)
  raw=tr.get();actual=[]
  for row in raw[:64*650].reshape(64,650)[:raw[-1]]:
   nf,n,nb=map(int,row[:3]);actual.append(dict(frontier=row[4:4+nf].tolist(),new=row[8:8+n].tolist(),beam=row[136:136+nb].tolist(),distances=row[392:392+nb].tolist()))
  assert actual==expected,(case,beam)
  # When the reachable pool has fewer than k entries, only valid prefix is meaningful.
  expected_ids=[v for d,v in heapq.nsmallest(10,[(d,v) for v,d in pool.items()])]
  assert out.get().tolist()==expected_ids+[4294967295]*(10-len(expected_ids))
  checks.append(dict(case=case,beam=beam,rounds=len(expected)))
print(json.dumps(dict(passed=True,checks=checks)))
