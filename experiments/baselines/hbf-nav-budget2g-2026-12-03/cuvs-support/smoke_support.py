"""Remote-only, one-config support probe. PREPARED, NOT EXECUTED.
Build and serving are separate processes; smoke proves neither 25M capacity nor recall.
"""
import argparse,json,os,socket,subprocess,time,threading,struct,gc
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('phase',choices=['build','serve']);p.add_argument('--out',required=True)
p.add_argument('--gpu',type=int,required=True);p.add_argument('--base',required=True);p.add_argument('--queries',required=True)
p.add_argument('--pq',type=int,default=64);p.add_argument('--bits',type=int,default=8)
p.add_argument('--degree',type=int,default=16);p.add_argument('--n',type=int,default=65536)
p.add_argument('--authorized-gpu-window',action='store_true')
a=p.parse_args()
assert a.authorized_gpu_window,'Require parent-authorized GPU window'
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server')
r=Path(a.out);r.mkdir(parents=True,exist_ok=True)
assert not (r/(a.phase+'.json')).exists(),'Never overwrite prior result'
uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def guard():
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 assert not [s for s in rows if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()], 'Foreign GPU context'
# Fresh uninterrupted idle window before CUDA imports/context.
for _ in range(30):guard();time.sleep(2)
os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
def watch():
 while True:
  time.sleep(2)
  try:guard()
  except Exception as e:
   (r/(a.phase+'.interrupted.json')).write_text(json.dumps({'error':str(e)}));os._exit(72)
threading.Thread(target=watch,daemon=True).start()
import numpy as np
import cupy as cp
import rmm,cuvs
from cuvs.neighbors import cagra
from cuvs.common import Resources
from rmm.allocators.cupy import rmm_cupy_allocator
cap=2*1024**3
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap))
rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
cp.cuda.runtime.free(0);free0,total=cp.cuda.runtime.memGetInfo()
def stat():
 c=mr.allocation_counts;used=total-cp.cuda.runtime.memGetInfo()[0]
 if a.phase=='serve':assert used-(total-free0)<=cap,'Observed outside-allocator allocation exceeds cap'
 return dict(current_bytes=int(c.current_bytes),peak_bytes=int(c.peak_bytes),physical_used=used,context_baseline=total-free0,cap=cap)
if a.base.endswith('.npy'):raw=np.load(a.base,mmap_mode='r')
else:
 with open(a.base,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 raw=np.memmap(a.base,dtype='<f4',mode='r',offset=8,shape=(n,d))
assert raw.ndim==2 and raw.shape[1]==512 and len(raw)>=a.n
result=dict(phase=a.phase,version=cuvs.__version__,params=vars(a),scope='support smoke only; no quality or full-corpus capacity claim',complete=False)
try:
 if a.phase=='build':
  from cuvs.preprocessing.quantize.pq import PQDatasetParams
  from cuvs.common.dataset import make_device_pq_dataset
  x=cp.asarray(np.asarray(raw[:a.n],dtype='f4'));cp.cuda.get_current_stream().synchronize()
  ip=cagra.IndexParams(metric='sqeuclidean',intermediate_graph_degree=max(64,a.degree*2),graph_degree=a.degree,build_algo='nn_descent')
  idx=cagra.build(ip,x);cp.cuda.runtime.deviceSynchronize();result['raw_graph_build_peak']=stat()
  comp=PQDatasetParams(pq_bits=a.bits,pq_dim=a.pq,vq_n_centers=128,kmeans_n_iters=10,vq_kmeans_trainset_fraction=.1,pq_kmeans_trainset_fraction=.1)
  dataset=make_device_pq_dataset(comp,x);cp.cuda.runtime.deviceSynchronize()
  cagra.save(str(r/'graph.bin'),idx,include_dataset=False);cp.cuda.runtime.deviceSynchronize()
  del idx,x;gc.collect()
  idx=cagra.Index();cagra.load(idx,str(r/'graph.bin'));cagra.update_dataset(idx,dataset);cp.cuda.runtime.deviceSynchronize()
  result['resident_after_raw_drop']=stat()
  result['serialization']='PQ Dataset owned separately in26.10; support smoke searches in same process, entire process2GiB capped'
  if a.queries.endswith('.npy'):query_raw=np.load(a.queries,mmap_mode='r')
  else:
   with open(a.queries,'rb') as f:qn,qd=struct.unpack('<II',f.read(8))
   query_raw=np.memmap(a.queries,dtype='<f4',mode='r',offset=8,shape=(qn,qd))
  qh=np.asarray(query_raw[:8],dtype='f4');assert qh.shape==(8,512)
  q=cp.asarray(qh);cp.cuda.get_current_stream().synchronize()
  resources=Resources();sp=cagra.SearchParams(itopk_size=128,search_width=1,algo='multi_cta')
  t=time.perf_counter();dd,ii=cagra.search(sp,idx,q,32,resources=resources);resources.sync()
  result['search_dispatch_sync_s']=time.perf_counter()-t
  ids=cp.asarray(ii).get();dist=cp.asarray(dd).get()
  assert np.isfinite(dist).all() and ((ids<a.n)|((ids==np.iinfo(np.uint32).max)&(dist==np.finfo(np.float32).max))).all()
  assert ((ids<a.n).sum(axis=1)>=10).all()
  result['serve_peak']=stat();result['valid_counts']=(ids<a.n).sum(axis=1).tolist()
  # CPU diagnostic over real subset; not full-corpus recall or eligibility.
  gt=[];answers=[]
  for qi in range(8):
   d2=np.empty(a.n,dtype='f8')
   for lo in range(0,a.n,4096):
    z=np.asarray(raw[lo:min(lo+4096,a.n)],dtype='f8')-qh[qi].astype('f8');d2[lo:lo+len(z)]=np.einsum('ij,ij->i',z,z)
   truth=np.lexsort((np.arange(a.n),d2))[:10];valid=ids[qi][ids[qi]<a.n];order=np.lexsort((valid,d2[valid]));answer=valid[order[:10]]
   gt.append(truth.tolist());answers.append(answer.tolist())
  result['cpu_fp64_subset_recall_at10']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(gt,answers)]));result['query_source_rows']=[0,8];result['cpu_exact_ids']=gt;result['refined_ids']=answers
 result['complete']=True
except Exception as e:
 result['error_type']=type(e).__name__;result['error']=str(e);raise
finally:(r/(a.phase+'.json')).write_text(json.dumps(result,indent=2)+'\n')
