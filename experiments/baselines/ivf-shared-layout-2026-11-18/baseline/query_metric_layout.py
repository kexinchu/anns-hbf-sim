"""Train-query moment layout; execute only cloudsys01. No test-set access."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='8'
import socket
assert socket.gethostname().startswith('cloudsys01'), 'remote cloudsys01 only'
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import faiss
faiss.omp_set_num_threads(8)
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--nprobe',type=int,default=64)
p.add_argument('--metric',choices=['l2','ip'],default='l2');p.add_argument('--index',default='ivf4096_pq12.faiss')
p.add_argument('--methods',default='query_metric,pca_geometry,radial_recursive,conditional_mean_recursive');p.add_argument('--shrink',type=float,default=64);p.add_argument('--capacity',type=int,default=10)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
t0=time.time();labels=np.load(a.data/'base_labels.npy');n=len(labels)
header=np.fromfile(a.base,dtype='<u4',count=2);assert int(header[0])==n
d=int(header[1]);base=np.memmap(a.base,dtype='<f4',mode='r',offset=8,shape=(n,d))
q=np.load(a.data/'train_queries.npz')['queries'].astype(np.float64)
index=faiss.read_index(str(a.data/a.index))
_,probes=index.quantizer.search(np.ascontiguousarray(q,dtype=np.float32),a.nprobe)
centers=np.load(a.data/'centroids.npy');gm=q.mean(0);gsecond=q.T@q/len(q)
gcov=gsecond-np.outer(gm,gm);_,gvec=np.linalg.eigh(gcov)
order=np.argsort(labels,kind='stable');ends=np.r_[0,np.flatnonzero(np.diff(labels[order]))+1,n]
methods=a.methods.split(',')
query_rows=[[] for _ in range(len(centers))]
for qi,row in enumerate(probes):
    for cid in row:query_rows[int(cid)].append(qi)
chunks={m:[] for m in methods};counts=[]
def partition(ids,features):
    if len(ids)<=a.capacity:return ids
    axis=np.var(features[ids],axis=0).argmax()
    mid=max(a.capacity,(len(ids)//(2*a.capacity))*a.capacity)
    # ID is an explicit tie breaker for deterministic identical feature values.
    loc=np.lexsort((ids,features[ids,axis]));left=ids[loc[:mid]];right=ids[loc[mid:]]
    return np.concatenate((partition(left,features),partition(right,features)))
for j,(lo,hi) in enumerate(zip(ends[:-1],ends[1:])):
    ids=order[lo:hi];cid=int(labels[ids[0]]);x=np.asarray(base[ids],dtype=np.float64)
    qc=q[query_rows[cid]];cnt=len(qc);counts.append(cnt)
    weight=cnt/(cnt+a.shrink) if cnt+a.shrink else 0.
    mu=weight*(qc.mean(0) if cnt else gm)+(1-weight)*gm
    second=weight*(qc.T@qc/cnt if cnt else gsecond)+(1-weight)*gsecond
    cov=(second-np.outer(mu,mu));cov=(cov+cov.T)/2
    eig,vec=np.linalg.eigh(cov);root=vec*np.sqrt(np.maximum(eig,0))[None,:]
    # Center on list centroid to reduce cancellation; score differences unchanged.
    z=x-centers[cid];qmu=mu-centers[cid]
    scalar=np.sum(z*z,axis=1)-2*z@qmu if a.metric=='l2' else z@mu
    features={'query_metric':np.column_stack((scalar,(2 if a.metric=='l2' else 1)*z@root)),
              'recursive_geometry':z,'local_eig_geometry':z@vec,'pca_geometry':z@gvec,'radial_recursive':(np.sum(z*z,axis=1) if a.metric=='l2' else -x@centers[cid])[:,None],
              'conditional_mean_recursive':scalar[:,None]}
    # Algebraic audit against shrunk second moments, on actual remote list data.
    if len(x)>1:
        delta=x[0]-x[1];b=np.dot(x[0],x[0])-np.dot(x[1],x[1])
        expect=(b-2*mu@delta)**2+4*delta@cov@delta if a.metric=='l2' else delta@second@delta
        observed=np.square(features['query_metric'][0]-features['query_metric'][1]).sum()
        assert np.isclose(observed,expect,rtol=1e-6,atol=1e-8),(observed,expect)
    for method in methods:chunks[method].append(ids[partition(np.arange(len(ids)),features[method])])
    if j%128==0:print(json.dumps({'lists':j,'elapsed_s':time.time()-t0}),flush=True)
meta={'host':socket.gethostname(),'train_queries':len(q),'metric':a.metric,'index':a.index,'nprobe':a.nprobe,'shrink_pseudocount':a.shrink,'capacity':a.capacity,'dim':d,'record_bytes':d*4,'vectors':n,'conditional_counts_quantiles':np.quantile(counts,[0,.25,.5,.75,1]).tolist(),'methods':{},'note':'Shared layouts; global full packing includes cross-list boundary tails equally across methods; no test queries read; covariance features not normalized.'}
for method,parts in chunks.items():
    permutation=np.concatenate(parts);assert np.array_equal(np.sort(permutation),np.arange(n))
    pages=np.empty(n,dtype=np.int32);pages[permutation]=np.arange(n)//a.capacity
    assert np.bincount(pages).max()<=a.capacity
    np.save(a.output/(method+'.npy'),pages)
    meta['methods'][method]={'sha256':hashlib.sha256(pages.tobytes()).hexdigest(),'pages':int(pages.max()+1)}
meta['elapsed_s']=time.time()-t0
(a.output/('query_metric_manifest_'+'-'.join(methods)+'.json')).write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
