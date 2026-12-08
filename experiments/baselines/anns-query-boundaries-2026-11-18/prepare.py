import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='4'
import time,json,hashlib,socket
from pathlib import Path
import numpy as np
import faiss
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent
DATA=Path('/home/kexin/DAC-2027/data/sift')
def fvec(p):
 a=np.memmap(p,dtype='<i4',mode='r'); d=int(a[0]); a=a.reshape(-1,d+1); assert np.all(a[:,0]==d); return a[:,1:].view('<f4')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
X=np.load(DATA/'sift_base.npy',mmap_mode='r'); Q=fvec(DATA/'sift_query.fvecs')[:256].copy()
G=np.memmap(DATA/'sift_groundtruth.ivecs',dtype='<i4',mode='r').reshape(-1,101)[:,1:11][:256].copy()
assert X.shape==(1000000,128)
faiss.omp_set_num_threads(4)
ip=ROOT/'index.faiss'; t=time.time()
if not ip.exists():
 idx=faiss.index_factory(128,'IVF1024,PQ16x8'); idx.cp.seed=1234;idx.pq.cp.seed=1234
 idx.train(fvec(DATA/'sift_learn.fvecs').copy());print('trained',time.time()-t,flush=True)
 idx.add(np.asarray(X));faiss.write_index(idx,str(ip))
else:idx=faiss.read_index(str(ip))
print('index_ready',time.time()-t,flush=True)
C=idx.quantizer.reconstruct_n(0,1024); cb=faiss.vector_to_array(idx.pq.centroids).reshape(16,256,8)
coarse,route=idx.quantizer.search(Q,64)
lists=[];codes=[];offset=[0]
for l in range(1024):
 n=idx.invlists.list_size(l);lists.append(faiss.rev_swig_ptr(idx.invlists.get_ids(l),n).copy());codes.append(faiss.rev_swig_ptr(idx.invlists.get_codes(l),n*16).reshape(n,16).copy());offset.append(offset[-1]+n)
ids=np.concatenate(lists);codes=np.concatenate(codes);offset=np.array(offset,'i8')
np.savez(ROOT/'index_arrays.npz',ids=ids,codes=codes,offset=offset,centers=C,codebooks=cb,queries=Q,gt=G,route=route,coarse=coarse)
tr=ROOT/'traces';tr.mkdir(exist_ok=True)
for qi,q in enumerate(Q):
 if (tr/f'q{qi:03d}.npz').exists():continue
 aid=[];ap=[];ad=[];ends=[];scan_ns=[]
 for l in route[qi]:
  a,b=offset[l:l+2];v=codes[a:b];start=time.perf_counter_ns()
  residual=q-C[l];lut=np.sum((cb-residual.reshape(16,1,8))**2,axis=2)
  approx=np.zeros(len(v),'f4')
  for m in range(16):approx+=lut[m,v[:,m]]
  scan_ns.append(time.perf_counter_ns()-start)
  vv=np.asarray(X[ids[a:b]],dtype='f4');dist=np.sum((vv-q)**2,axis=1)
  aid.append(ids[a:b]);ap.append(approx);ad.append(dist);ends.append(sum(len(z) for z in aid))
 np.savez_compressed(tr/f'q{qi:03d}.npz',ids=np.concatenate(aid),approx=np.concatenate(ap),exact=np.concatenate(ad),ends=ends,scan_ns=scan_ns)
 if qi%32==0:print('trace',qi,time.time()-t,flush=True)
manifest=dict(host=socket.gethostname(),faiss=faiss.__version__,nbase=len(X),nquery=len(Q),index='IVF1024,PQ16x8',seed=1234,seconds=time.time()-t,
 inputs={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in [DATA/'sift_base.npy',DATA/'sift_learn.fvecs',DATA/'sift_query.fvecs',DATA/'sift_groundtruth.ivecs']},
 index_sha256=sha(ip),script_sha256=sha(Path(__file__)),scope='offline real ADC/distance traces; exact labels not online-free')
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2));print('complete',manifest['seconds'],flush=True)
