"""Remote-only, one-config support probe. PREPARED, NOT EXECUTED.
Build and serving are separate processes; smoke proves neither 25M capacity nor recall.
"""
import argparse,json,os,socket,subprocess,time,threading,struct,gc
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('phase',choices=['build','serve']);p.add_argument('--out',required=True)
p.add_argument('--gpu',type=int,required=True);p.add_argument('--base',required=True);p.add_argument('--queries',required=True)
p.add_argument('--pq',type=int,default=32);p.add_argument('--bits',type=int,default=8)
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
from cuvs.neighbors import ivf_pq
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
result=dict(complete=False,phase=a.phase,version=cuvs.__version__,params=vars(a),scope='Official IVF-PQ support smoke only; not full-corpus quality or performance')
try:
 if a.phase=='build':
  x=cp.asarray(np.asarray(raw[:a.n],dtype='f4'));cp.cuda.get_current_stream().synchronize()
  ip=ivf_pq.IndexParams(n_lists=256,metric='sqeuclidean',pq_bits=a.bits,pq_dim=a.pq,kmeans_n_iters=20,kmeans_trainset_fraction=.5,add_data_on_build=False,conservative_memory_allocation=True)
  idx=ivf_pq.build(ip,x);cp.cuda.runtime.deviceSynchronize()
  indices=cp.arange(a.n,dtype=cp.int64);ivf_pq.extend(idx,x,indices);cp.cuda.runtime.deviceSynchronize()
  result['build_peak']=stat();ivf_pq.save(str(r/'index.bin'),idx)
 else:
  idx=ivf_pq.load(str(r/'index.bin'));cp.cuda.runtime.deviceSynchronize();result['loaded']=stat()
  with open(a.queries,'rb') as f:qn,qd=struct.unpack('<II',f.read(8))
  qh=np.asarray(np.memmap(a.queries,dtype='<f4',mode='r',offset=8,shape=(qn,qd))[:8]);q=cp.asarray(qh)
  cp.cuda.get_current_stream().synchronize();resources=Resources()
  dd,ii=ivf_pq.search(ivf_pq.SearchParams(n_probes=32,max_internal_batch_size=8),idx,q,1024,resources=resources);resources.sync()
  ids=cp.asarray(ii).get();dist=cp.asarray(dd).get();assert ids.dtype==np.dtype('int64') and dist.dtype==np.dtype('float32')
  assert np.isfinite(dist).all();valid=ids<a.n;assert ((ids>=0)&valid).all(),'Smoke requires enough valid candidates'
  result['actual_return_dtypes']=[str(dist.dtype),str(ids.dtype)];result['serve_peak']=stat()
  rows=[]
  for qi in range(8):
   assert len(set(ids[qi]))==1024
   exact=np.empty(a.n,dtype='f8')
   for lo in range(0,a.n,4096):
    z=np.asarray(raw[lo:min(lo+4096,a.n)],dtype='f8')-qh[qi].astype('f8');exact[lo:lo+len(z)]=np.einsum('ij,ij->i',z,z)
   gt=np.lexsort((np.arange(a.n),exact))[:10];cand=np.asarray(raw[ids[qi]],dtype='f4');dv=cp.asarray(cand);dq=cp.asarray(qh[qi])
   gpu=cp.sum((dv-dq)**2,axis=1).get();cpu=np.sum((cand-qh[qi])**2,axis=1,dtype=np.float32);assert np.allclose(gpu,cpu,rtol=3e-6,atol=1e-5)
   ans=ids[qi][np.lexsort((ids[qi],gpu))[:10]];rows.append(dict(query=qi,recall=len(set(ans)&set(gt))/10,max_score_error=float(np.max(np.abs(gpu-cpu)))))
  result['training_subset_diagnostics']=rows;result['serve_peak_after_refinement']=stat()
 result['complete']=True
except Exception as e:
 result['error_type']=type(e).__name__;result['error']=str(e);raise
finally:(r/(a.phase+'.json')).write_text(json.dumps(result,indent=2)+'\n')
