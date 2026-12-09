#!/usr/bin/env python3
"""Build native cuVS IVF-PQ, bounded chunk input; never copy full raw vectors."""
import argparse,json,time,hashlib,struct,os,gc
from pathlib import Path
import numpy as np
import cupy as cp
import cuvs,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--pq',type=int,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--fixed-from',type=Path);p.add_argument('--name');a=p.parse_args()
a.root.mkdir(parents=True,exist_ok=True);out=a.root/(a.name or f'pq{a.pq}');assert not out.exists();out.mkdir()
raw=Path('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
with raw.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
base=np.memmap(raw,dtype='<f4',mode='r',offset=8,shape=(n,d));assert d==512
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
cp.cuda.runtime.free(0);context_before=cp.cuda.runtime.memGetInfo()
def stat():
 c=mr.allocation_counts
 return dict(current_bytes=int(c.current_bytes),peak_bytes=int(c.peak_bytes),total_bytes=int(c.total_bytes),cuda_free_total=cp.cuda.runtime.memGetInfo())
train_n=16384 if a.smoke else 131072;nlist=128 if a.smoke else 4096
rng=np.random.default_rng(20261124);train_ids=np.sort(rng.choice(n,train_n,replace=False));np.save(out/'train_ids.npy',train_ids)
t=time.perf_counter();train=cp.asarray(np.ascontiguousarray(base[train_ids]));params=ivf_pq.IndexParams(n_lists=nlist,metric='sqeuclidean',kmeans_n_iters=20,kmeans_trainset_fraction=1.0,pq_bits=8,pq_dim=a.pq,codebook_kind='subspace',force_random_rotation=False,add_data_on_build=False,conservative_memory_allocation=True)
if a.fixed_from:
 from cuvs.cluster import kmeans
 refindex=ivf_pq.load(str(a.fixed_from/'index.bin'))
 centers_pad=cp.asarray(refindex.centers_padded).copy();centers_rot=cp.asarray(refindex.centers_rot).copy();rotation=cp.asarray(refindex.rotation_matrix).copy()
 train_labels=cp.asarray(np.load(a.fixed_from/'labels.npy',mmap_mode='r')[train_ids].astype(np.int64))
 assert np.array_equal(cp.asnumpy(rotation),np.eye(d,dtype=np.float32)),"expected identity rotation"
 residual=cp.ascontiguousarray(train-centers_pad[:,:d][train_labels])
 pq_len=d//a.pq;books=cp.empty((a.pq,pq_len,256),cp.float32)
 km=kmeans.KMeansParams(n_clusters=256,metric='sqeuclidean',max_iter=20,tol=1e-5,n_init=1,init_method='KMeansPlusPlus')
 for j in range(a.pq):
  book, inertia, niters=kmeans.fit(km,cp.ascontiguousarray(residual[:,j*pq_len:(j+1)*pq_len]));books[j]=cp.asarray(book).T
  if j%32==0:print(json.dumps(dict(event='fixed_coarse_codebook',subspace=j)),flush=True)
 del refindex,residual,train_labels,book;gc.collect()
 index=ivf_pq.build_precomputed(params,d,books,centers_pad,centers_rot,rotation)
else:index=ivf_pq.build(params,train)
cp.cuda.runtime.deviceSynchronize();train_seconds=time.perf_counter()-t
centers=cp.asnumpy(cp.asarray(index.centers_padded))[:,:d].copy();np.save(out/'centers.npy',centers)
if a.fixed_from:assert np.array_equal(np.load(a.fixed_from/'centers.npy'),centers),'coarse centroids changed'
del train;gc.collect();cp.get_default_pinned_memory_pool().free_all_blocks()
print(json.dumps(dict(event='trained',pq=a.pq,seconds=train_seconds,memory=stat())),flush=True)
count=65536 if a.smoke else n;chunk=131072;times=[]
for lo in range(0,count,chunk):
 hi=min(count,lo+chunk);t=time.perf_counter();x=cp.asarray(np.ascontiguousarray(base[lo:hi]));ids=cp.arange(lo,hi,dtype=cp.int64)
 ivf_pq.extend(index,x,ids);cp.cuda.runtime.deviceSynchronize();times.append(time.perf_counter()-t)
 del x,ids;gc.collect();cp.get_default_pinned_memory_pool().free_all_blocks()
 if lo//chunk%8==0 or hi==count:print(json.dumps(dict(event='extended',pq=a.pq,count=hi,seconds=sum(times),memory=stat())),flush=True)
assert len(index)==count
t=time.perf_counter();ivf_pq.save(str(out/'index.bin'),index);cp.cuda.runtime.deviceSynchronize()
labels=np.full(count,2**32-1,np.uint32);sizes=cp.asnumpy(cp.asarray(index.list_sizes)).astype(np.int64);order=np.empty(count,np.int64);off=0
for label,size in enumerate(sizes):
 if size:
  ii=cp.asnumpy(cp.asarray(index.list_indices(label,n_rows=int(size))))
  assert np.all(labels[ii]==2**32-1);labels[ii]=label;order[off:off+len(ii)]=ii;off+=len(ii)
assert off==count and np.all(labels!=2**32-1)
np.save(out/'labels.npy',labels);np.save(out/'list_sizes.npy',sizes);np.save(out/'list_order.npy',order)
if a.fixed_from:assert np.array_equal(np.load(a.fixed_from/'labels.npy'),labels),'partition changed'
j=dict(complete=True,fixed_from=str(a.fixed_from),pq_dim=a.pq,pq_bits=8,nlist=nlist,N=count,D=d,cuvs_version=cuvs.__version__,rmm_version=rmm.__version__,train_seconds=train_seconds,extend_seconds=sum(times),serialize_export_seconds=time.perf_counter()-t,memory=stat(),context_before=context_before,raw_path=str(raw),raw_bytes=raw.stat().st_size,raw_mtime_ns=raw.stat().st_mtime_ns,metric='squared L2 FP32; no normalization',train_ids_sha256=hashlib.sha256(train_ids.tobytes()).hexdigest(),centers_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(j,indent=2)+'\n');print(json.dumps(j),flush=True)
