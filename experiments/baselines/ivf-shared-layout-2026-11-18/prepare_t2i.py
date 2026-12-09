"""Independent cross-modal T2I10M experiment with learn/public query separation."""
from pathlib import Path
import hashlib,json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R/'t2i';D.mkdir(exist_ok=True)
SRC=Path('/home/kec23008/docker-sys/OOD-ANNS/data/Text2Image10M')
faiss.omp_set_num_threads(8)
def read(path):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 assert path.stat().st_size==8+4*n*d
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
def log(step,**kw):print(dict(step=step,time=time.time(),**kw),flush=True)
public=read(SRC/'query.10K.fbin')
unique_ids=np.unique(public,axis=0,return_index=True)[1]
rng=np.random.default_rng(20261118);perm=rng.permutation(np.sort(unique_ids))
for split,ids in dict(validation=perm[:1024],test=perm[1024:2048],confirmation=perm[2048:]).items():np.savez(D/(split+'_queries.npz'),queries=public[ids],query_ids=ids)
learn=read(SRC/'query.train.10M.fbin');sample_ids=np.sort(rng.choice(len(learn),40000,replace=False))
# Sequential loading avoids uncached random page reads on the source HDD.
learn=np.array(learn,copy=True);sample=learn[sample_ids];del learn
exclude={row.tobytes() for row in public};keep=[]
for i,row in enumerate(sample):
 key=row.tobytes()
 if key not in exclude:keep.append(i);exclude.add(key)
 if len(keep)==32768:break
assert len(keep)==32768
np.savez(D/'train_queries.npz',queries=sample[keep],query_ids=sample_ids[keep])
meta=dict(base=str(SRC/'base.10M.fbin'),shape=[10000000,200],metric='inner_product',record_bytes=800,vectors_per_page=5,page_bytes=4096,seed=20261118,train_queries=32768,validation_queries=1024,test_queries=1024,confirmation_queries=len(perm)-2048,public_unique=len(perm),train_source=str(SRC/'query.train.10M.fbin'),train_primary_url='https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.learn.50M.fbin',public_primary_url='https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.public.100K.fbin',provenance_script='https://raw.githubusercontent.com/matchyc/RoarGraph/main/prepare_data.sh',train_vs_public_content_overlap=0,train_dedup=True)
(D/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');log('split_ready')
x=np.array(read(SRC/'base.10M.fbin'),copy=True);log('base_loaded')
path=D/'ivf4096_pq20.faiss'
if path.exists():index=faiss.read_index(str(path))
else:
 index=faiss.IndexIVFPQ(faiss.IndexFlatIP(200),200,4096,20,8,faiss.METRIC_INNER_PRODUCT)
 index.cp.seed=20261118;index.cp.niter=15;index.pq.cp.seed=20261118;index.pq.cp.niter=15
 sample_ids=rng.choice(len(x),262144,replace=False);np.save(D/'quantizer_train_ids.npy',sample_ids)
 index.train(np.ascontiguousarray(x[sample_ids]));log('trained')
 for lo in range(0,len(x),200000):index.add(np.ascontiguousarray(x[lo:lo+200000]))
 faiss.write_index(index,str(path));log('indexed')
np.save(D/'centroids.npy',index.quantizer.reconstruct_n(0,4096))
labels=np.empty(len(x),dtype=np.int32)
for li in range(4096):
 ids=faiss.rev_swig_ptr(index.invlists.get_ids(li),index.invlists.list_size(li));labels[ids]=li
np.save(D/'base_labels.npy',labels)
q=np.load(D/'validation_queries.npz')['queries'];flat=faiss.IndexFlatIP(200);flat.add(x)
dd,gt=flat.search(q,10);np.savez(D/'validation_gt.npz',ids=gt,distances=dd);del flat;log('validation_gt')
threshold=np.einsum('qkd,qd->qk',x[gt].astype(np.float64),q.astype(np.float64)).min(axis=1)
rows=[]
for probes in (16,32,64,128,256):
 index.nprobe=probes;t=time.perf_counter();scores,ids=index.search(q,512);elapsed=time.perf_counter()-t
 exact=np.einsum('qkd,qd->qk',x[ids].astype(np.float64),q.astype(np.float64))
 for width in (32,64,128,256,512):
  good=np.minimum(10,(exact[:,:width]>=threshold[:,None]).sum(axis=1))/10
  result=np.take_along_axis(ids[:,:width],np.argsort(-exact[:,:width],axis=1,kind='stable')[:,:10],axis=1)
  strict=[len(set(a)&set(b))/10 for a,b in zip(result,gt)]
  rows.append(dict(nprobe=probes,rerank=width,recall=float(np.mean(strict)),tie_aware_recall=float(good.mean()),fraction_ge90=float(np.mean(good>=.9)),search512_s=elapsed,fp64=True,tolerance=0))
 np.savez_compressed(D/('validation_p'+str(probes)+'_candidates.npz'),ids=ids,scores=scores)
 log('quality',rows=rows[-5:])
(D/'validation_grid.json').write_text(json.dumps(rows,indent=2)+'\n');log('PREPARATION_COMPLETE')
