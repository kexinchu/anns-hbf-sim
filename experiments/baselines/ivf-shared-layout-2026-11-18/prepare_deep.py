"""Remote-only frozen DEEP10M IVF experiment preparation."""
from pathlib import Path
import json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent
D=R/'data'
D.mkdir(exist_ok=True)
SRC=Path('/home/kec23008/GC-ANNS/datasets/deep10m')
def matrix(path):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 assert path.stat().st_size==8+4*n*d
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
def dump(name,obj):(D/name).write_text(json.dumps(obj,indent=2)+'\n')
def phase(name,**kw):print(json.dumps(dict(phase=name,time=time.time(),**kw)),flush=True)
x=matrix(SRC/'base.10M.fbin');q=matrix(SRC/'query.public.10K.fbin')
faiss.omp_set_num_threads(16)
unique_ids=np.unique(q,axis=0,return_index=True)[1]
rng=np.random.default_rng(20261118)
order=rng.permutation(np.sort(unique_ids))
sets=dict(train=order[:4096],validation=order[4096:5120],test=order[5120:6144],confirmation=order[6144:])
assert len(order)>=8192
for split,ids in sets.items():np.savez(D/(split+'_queries.npz'),query_ids=ids,queries=np.ascontiguousarray(q[ids]))
dump('manifest.json',dict(host='cloudsys01.engr.uconn.edu',base=str(SRC/'base.10M.fbin'),shape=list(x.shape),query_file=str(SRC/'query.public.10K.fbin'),official_queries=len(q),unique_queries=len(order),seed=20261118,split_sizes={s:len(v) for s,v in sets.items()},layout_training_only='train',selection_only='validation',test_policy='freeze before any results',metric='squared L2',vectors_per_page=10,page_bytes=4096,record_bytes=384,faiss=faiss.__version__,threads=16))
phase('split_ready',unique_queries=len(order))
index_file=D/'ivf4096_pq12.faiss'
if index_file.exists():index=faiss.read_index(str(index_file))
else:
 index=faiss.IndexIVFPQ(faiss.IndexFlatL2(x.shape[1]),x.shape[1],4096,12,8)
 index.cp.seed=20261118;index.cp.niter=15
 index.pq.cp.seed=20261118;index.pq.cp.niter=15
 sample=rng.choice(len(x),262144,replace=False)
 np.save(D/'quantizer_train_ids.npy',sample)
 phase('train_start')
 x=np.array(x,copy=True);index.train(np.ascontiguousarray(x[np.sort(sample)]));phase('train_end')
 for lo in range(0,len(x),200000):
  index.add(np.ascontiguousarray(x[lo:lo+200000]))
  if lo%1000000==0:phase('add',n=index.ntotal)
 faiss.write_index(index,str(index_file));phase('index_saved')
centroids=index.quantizer.reconstruct_n(0,index.nlist)
np.save(D/'centroids.npy',centroids)
labels=np.empty(len(x),dtype=np.int32)
for li in range(index.nlist):
 ids=faiss.rev_swig_ptr(index.invlists.get_ids(li),index.invlists.list_size(li))
 labels[ids]=li
np.save(D/'base_labels.npy',labels)
phase('structure_ready')
for split in ('validation',):
 qq=np.ascontiguousarray(q[sets[split]])
 flat=faiss.IndexFlatL2(x.shape[1]);flat.add(np.asarray(x))
 phase('exact_start',split=split)
 dist,gt=flat.search(qq,10)
 np.savez(D/(split+'_gt.npz'),ids=gt,distances=dist)
 del flat
 phase('exact_end',split=split)
 rows=[]
 for probes in (16,32,64,128,256):
  index.nprobe=probes;t=time.perf_counter()
  scores,ids=index.search(qq,512)
  seconds=time.perf_counter()-t
  exact=np.square(x[ids]-qq[:,None,:]).sum(axis=2)
  for width in (32,64,128,256,512):
   selected=np.take_along_axis(ids[:,:width],np.argsort(exact[:,:width],axis=1)[:,:10],axis=1)
   recall=np.asarray([len(set(a)&set(b))/10 for a,b in zip(selected,gt)])
   rows.append(dict(nprobe=probes,rerank=width,recall=float(recall.mean()),fraction_ge90=float(np.mean(recall>=.9)),search512_seconds=seconds))
  np.savez_compressed(D/(split+'_p'+str(probes)+'_candidates.npz'),ids=ids,scores=scores)
  phase('quality',rows=rows[-5:])
 dump('validation_grid.json',rows)
phase('PREPARATION_COMPLETE')
