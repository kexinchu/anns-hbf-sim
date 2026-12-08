import argparse,json,struct,time
from pathlib import Path
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from stream_page_store import PageStore
from rate_limited_store import VisibleRateStore
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
up=rmm.mr.CudaMemoryResource();limited=rmm.mr.LimitingResourceAdaptor(up,8*1024**3);stats=rmm.mr.StatisticsResourceAdaptor(limited);rmm.mr.set_current_device_resource(stats);cp.cuda.set_allocator(rmm_cupy_allocator)
base='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin';query='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'
with open(base,'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(base,dtype='<f4',offset=8,shape=(n,d),mode='r');q=np.memmap(query,dtype='<f4',offset=8,shape=(10000,d),mode='r')[:8].copy()
rng=np.random.default_rng(197)
ids=rng.integers(0,n,(8,128),dtype=np.int64);assert all(len(set(v))==128 for v in ids)
pages=np.unique(ids//2);rank=pages[::2];store=VisibleRateStore(PageStore(base,rank,len(rank),chunk_pages=64),1e7)
truth=[];dd=[]
for i in range(8):
 dist=np.square(x[ids[i]].astype('f8')-q[i].astype('f8')).sum(axis=1);ix=np.lexsort((ids[i],dist))[:10];truth.append(ids[i,ix]);dd.append(dist[ix])
rows=[]
for mode in ['stream','native']:
 for rep in range(4):
  t=time.perf_counter_ns();ticket=store.begin(pages);answer,dist,m=store.finish(ticket,ids,q,mode);wall=(time.perf_counter_ns()-t)/1e6
  assert np.array_equal(answer,np.asarray(truth)),(mode,answer,truth)
  err=float(np.max(np.abs(dist-np.asarray(dd))));assert np.allclose(dist,np.asarray(dd),rtol=2e-6,atol=1e-5),(mode,err)
  assert m['transferred_bytes']==4096*(len(pages)-len(rank))
  assert all(z['visible_granted_host_ns']>=z['visible_not_before_ns'] for z in m['chunks'])
  rows.append(dict(mode=mode,repeat=rep,wall_ms=wall,fp64_max_abs_error=err,peak_bytes=int(stats.allocation_counts.peak_bytes),**m))
  print(mode,rep,wall,err,flush=True)
(a.output/'result.json').write_text(json.dumps(dict(rows=rows,cache=store.meta,complete=True),indent=2)+'\n')
print('PASS',flush=True)
