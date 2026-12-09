import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ctypes as C,json,time,random,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
os.sched_setaffinity(0,{0})
X=np.load('/home/kexin/DAC-2027/data/sift/sift_base.npy',mmap_mode='r')
z=np.load(ROOT/'index_arrays.npz');Q=z['queries'];route=z['route'];centers=z['centers']
lib=C.CDLL(str(ROOT/'kernels.so'))
for name in ['sparse_q','sparse_v','compact_q','indexed_q']:
 getattr(lib,name).argtypes=[C.c_void_p]*4+[C.c_int]*3
native=lib.indexed_q
# Touch data before timing: this is a resident CPU operator experiment, not an SSD measurement.
float(X.sum());rng=np.random.default_rng(1234)
allsel={}
for qi in range(256):
 t=np.load(ROOT/'traces'/f'q{qi:03d}.npz');n=int(t['ends'][7]);rank=np.lexsort((t['ids'][:n],t['approx'][:n]))[:512]
 allsel[qi]=t['ids'][rank].copy()
# Additional related-query test: actual benchmark queries, never duplicated within a batch.
# Select nearest query embeddings from the unused query pool, not nearest database vectors.
fq=np.memmap('/home/kexin/DAC-2027/data/sift/sift_query.fvecs',dtype='i4',mode='r').reshape(-1,129)[:,1:].view('f4')
related=[]
for seed in [256,512]:
 dd=np.sum((fq[256:]-fq[seed])**2,axis=1);related.extend((np.argsort(dd,kind='stable')[:32]+256).tolist())
qextra=np.ascontiguousarray(fq[related]);Q=np.concatenate([Q,qextra]);off=z['offset'];code=z['codes'];cb=z['codebooks'];idbase=z['ids']
for qi in range(256,320):
 q=Q[qi];rr=np.argsort(np.sum((centers-q)**2,axis=1))[:8];ii=[];aa=[]
 for l in rr:
  a,e=off[l:l+2];v=code[a:e];lut=np.sum((cb-(q-centers[l]).reshape(16,1,8))**2,axis=2);ds=np.zeros(e-a,'f4')
  for m in range(16):ds+=lut[m,v[:,m]]
  ii.append(idbase[a:e]);aa.append(ds)
 ii=np.concatenate(ii);aa=np.concatenate(aa);allsel[qi]=ii[np.lexsort((ii,aa))[:512]]
rows=[];trace={'related_original_query_ids':np.array(related)};modes=['indexed_sparse','gather_sparse','shared_sparse','dense_blas','blocked_blas']
for split,start in [('dev',0),('test',128),('related_test',256)]:
 for order in (['consecutive','centroid_grouped'] if split!='related_test' else ['nearest_real_queries']):
  pool=np.arange(start,start+128)
  if order=='centroid_grouped':pool=pool[np.argsort(route[pool,0],kind='stable')]
  for b in [8,32]:
   for r in [128,512]:
    for batch in range(2):
     qi=pool[batch*b:(batch+1)*b] if split!='related_test' else np.arange(256+batch*32,256+batch*32+b)
     q=np.ascontiguousarray(Q[qi]);ids=np.ascontiguousarray([allsel[i][:r] for i in qi]);
     un,inv=np.unique(ids,return_inverse=True);n=len(un);inv=inv.reshape(b,r)
     mask=np.zeros((b,n),'u1');mask[np.arange(b)[:,None],inv]=1
     out=np.zeros((b,n),'f4');direct=np.zeros((b,r),'f4');qn=(q*q).sum(1)
     key=f'{split}_{order}_b{b}_r{r}_{batch}';trace[key+'_queries']=qi;trace[key+'_ids']=ids
     def run(mode):
      if mode=='indexed_sparse':
       native(X.ctypes.data,q.ctypes.data,ids.ctypes.data,direct.ctypes.data,r,b,128);return direct.copy()
      if mode=='gather_sparse':
       # Charge gather and map creation; vectorized NumPy baseline additionally checks native indexed sparse.
       v=X[ids];return np.sum((v-q[:,None,:])**2,axis=2)
      v=np.ascontiguousarray(X[un]) # shared gather charged on every call
      if mode=='shared_sparse':
       lib.sparse_v(v.ctypes.data,q.ctypes.data,mask.ctypes.data,out.ctypes.data,n,b,128)
       return out[np.arange(b)[:,None],inv]
      if mode=='dense_blas':
       d=qn[:,None]+(v*v).sum(1)[None,:]-2*(q@v.T)
       return d[np.arange(b)[:,None],inv]
      result=np.empty((b,n),'f4')
      for a in range(0,n,256):
       e=min(n,a+256);active=np.flatnonzero(mask[:,a:e].any(1));vv=v[a:e];qq=q[active]
       dd=(qq*qq).sum(1)[:,None]+(vv*vv).sum(1)[None,:]-2*(qq@vv.T)
       result[active[:,None],np.arange(a,e)]=dd
      return result[np.arange(b)[:,None],inv]
     ref=run('indexed_sparse');err={}
     for mode in modes:
      val=run(mode);err[mode]=float(np.max(np.abs(val-ref)));assert np.array_equal(val,ref),(mode,err[mode])
     times={m:[] for m in modes}
     for rep in range(7):
      shuffled=modes.copy();random.Random(1234+rep).shuffle(shuffled)
      for mode in shuffled:
       t=time.perf_counter_ns();val=run(mode);times[mode].append((time.perf_counter_ns()-t)/1e6)
     row=dict(key=key,split=split,order=order,batch=b,r=r,unique_vectors=n,active_pairs=b*r,dense_pairs=b*n,reuse=(b*r)/n,
              active_density=r/n,raw_ms=times,median_ms={m:float(np.median(v)) for m,v in times.items()},max_abs_error=err)
     rows.append(row);print(json.dumps({k:row[k] for k in ['key','reuse','median_ms']}),flush=True)
# A small ordinary selector: only metadata available before scoring, threshold fit on development.
best=None
for reuse in [1.,1.05,1.1,1.25,1.5,2,4,8,1e9]:
 for target in ['shared_sparse','dense_blas','blocked_blas']:
  cost=sum(x['median_ms'][target if x['reuse']>=reuse else 'indexed_sparse'] for x in rows if x['split']=='dev')
  if best is None or cost<best[0]:best=(cost,reuse,target)
for x in rows:x['ordinary_selector']=best[2] if x['reuse']>=best[1] else 'indexed_sparse'
summary=dict(scope='resident exact-refinement CPU operator; 1 thread core0; no AMX; no SSD time; gather and output selection included',
 ordinary_selector=dict(reuse_threshold=best[1],shared_method=best[2]),rows=rows)
(ROOT/'batch_summary.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(ROOT/'batch_demands.npz',**trace)
