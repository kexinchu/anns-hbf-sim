"""Official CAGRA graph + custom paged traversal, performance pilot; uncalibrated memory model.
Real CUDA consumes bounded pages after EventLab/OnlineHbm completion permission.
No conversion of GPU wall time into model time; no performance claim.
"""
import argparse, hashlib, json, os, pathlib, subprocess, time
import numpy as np
import cupy as cp
import cuvs
from cuvs.neighbors import cagra

ap=argparse.ArgumentParser();ap.add_argument('--server',required=True);ap.add_argument('--out',required=True);ap.add_argument('--n',type=int,default=1000000);ap.add_argument('--queries',type=int,default=8);ap.add_argument('--corrupt',action='store_true');ap.add_argument('--dataset',required=True)
a=ap.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
assert a.n in (4096,16384,1000000) and 1<=a.queries<=16
def vecs(path,dtype):
 arr=np.memmap(path,dtype='int32',mode='r');dim=int(arr[0]);arr=arr.reshape(-1,dim+1)
 assert np.all(arr[:,0]==dim)
 return np.ascontiguousarray(arr[:,1:].view(dtype))
base=pathlib.Path(a.dataset)
x=vecs(base/'sift_base.fvecs','float32');queries=vecs(base/'sift_query.fvecs','float32');official=vecs(base/'sift_groundtruth.ivecs','int32')
assert x.shape==(1000000,128) and queries.shape==(10000,128) and official.shape[0]==10000
assert np.all(x==np.floor(x)) and np.all(x>=0) and np.all(x<=255)
qids=np.arange(a.queries)* (10000//a.queries);q=queries[qids];truth=official[qids,:10]
# Independent exact integer check of the selected official GT, allowing distance ties.
xi=x.astype('int32');norm=(xi*xi).sum(axis=1,dtype='int64')
for qq,gt in zip(q,truth):
 z=qq.astype('int32');dist=norm+(z*z).sum(dtype='int64')-2*(xi@z).astype('int64')
 assert np.array_equal(np.sort(dist[gt]),np.sort(np.partition(dist,9)[:10]))
del xi,norm
build_start=time.perf_counter();dx=cp.asarray(x);idx=cagra.build(cagra.IndexParams(metric='sqeuclidean',graph_degree=32,intermediate_graph_degree=64,build_algo='nn_descent'),dx)
cp.cuda.runtime.deviceSynchronize();build_seconds=time.perf_counter()-build_start
graph=cp.asarray(idx.graph).get().astype('uint32');assert graph.shape==(a.n,32) and graph.max()<a.n
_,native=cagra.search(cagra.SearchParams(itopk_size=128),idx,cp.asarray(q),10);native=cp.asarray(native).get()
# Synchronous host-observed API time, resident input/output; not kernel-only time.
from cuvs.common import Resources
handle=Resources(stream=cp.cuda.Stream.null.ptr)
bench=[]
for itopk in (128,512):
 params=cagra.SearchParams(itopk_size=itopk)
 allids=[]
 for off in range(0,10000,256):
  dd,ii=cagra.search(params,idx,cp.asarray(queries[off:off+256]),10,resources=handle);handle.sync()
  allids.extend(cp.asarray(ii).get().tolist())
 quality=float(np.mean([len(set(u)&set(v))/10 for u,v in zip(allids,official[:,:10])]))
 (out/f'ids-{itopk}.json').write_text(json.dumps(allids))
 for batch in (1,32,256):
  dq=cp.asarray(queries[:1024])
  for reuse in (False,True):
   kw={'resources':handle} if reuse else {}
   for w in range(3):
    dd,ii=cagra.search(params,idx,dq[:batch],10,**kw);cp.cuda.runtime.deviceSynchronize()
   samples=[]
   for repeat in range(3):
    for off in range(0,128 if batch==1 else 1024,batch):
     inp=dq[off:off+batch];cp.cuda.runtime.deviceSynchronize();t=time.perf_counter()
     dd,ii=cagra.search(params,idx,inp,10,**kw);cp.cuda.runtime.deviceSynchronize()
     samples.append(time.perf_counter()-t)
   row={'itopk':itopk,'batch':batch,'reuse_resources':reuse,'seconds':samples,'qps':batch/float(np.mean(samples)),'recall_10000':quality}
   bench.append(row);print(json.dumps({k:v for k,v in row.items() if k!='seconds'}),flush=True)
(out/'report.json').write_text(json.dumps({'benchmark':bench,'graph_sha256':hashlib.sha256(graph.tobytes()).hexdigest(),'build_seconds':build_seconds,'cuvs':cuvs.__version__,'calibrated_hbf':False},indent=2))
