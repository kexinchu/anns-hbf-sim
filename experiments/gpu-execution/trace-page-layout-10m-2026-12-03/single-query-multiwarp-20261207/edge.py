import os,sys,json,time,subprocess,ctypes,hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent;os.environ.update(CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
UUID='GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80'
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 for line in s.splitlines():
  u,p=line.split(',');assert u.strip()!=UUID or int(p)==os.getpid(),s
 return s
guard()
import cupy as cp
full_backing='--full-backing' in sys.argv
cp.get_default_memory_pool().set_limit(size=(16 if full_backing else 1)<<30)
mod=cp.RawModule(path=str(P/'resident.cubin'),enable_cooperative_groups=True);fn=mod.get_function('resident')
cudart=ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so');cudart.cudaEventRecordWithFlags.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint]
def rec(e,s):assert cudart.cudaEventRecordWithFlags(e.ptr,s.ptr,1)==0
R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');N=10000000;NP=(N+2)//3
cache=cp.empty((16384,1024),'u4');slots=cp.empty(NP,'i4');flags=cp.empty(N,'u4');scores=cp.empty(N,'f4');pe=cp.empty(NP,'u4');tasks=cp.empty(1024,'u4');nav=cp.empty(4096,'u4');best=cp.empty(256,'u8');state=cp.empty(64,'u4');stamps=cp.empty(1032,'u8');trace=cp.empty((128,5504),'u4');pt=cp.empty((16384,5),'u8');pi=cp.empty(16384,'u4');source_map=cp.empty(NP,'i4')
summary=[];gates=[];outdir=P/'results';outdir.mkdir(exist_ok=True)
profile='--profile' in sys.argv;small='--small' in sys.argv
suffix='_full' if full_backing else ''
if full_backing:
 guard();free,total=cp.cuda.runtime.memGetInfo();assert free>24*(1<<30)
 fullsource=cp.empty((NP,1024),'u4');source_map[:]=cp.arange(NP,dtype='i4');last_layout=None;backend_records=[]
 meta=json.loads((R/'inputs.json').read_text());X=np.memmap(meta['base'],'f4',mode='r',shape=(25000000,200));G=np.memmap(meta['graph'],'u4',mode='r',shape=(N,64))
if '--edge' in sys.argv:
 edge_results=[]
 for case in ['ties_dense','duplicate_self','missing_page']:
  n=128;payload=np.zeros(((n+2)//3,1024),'u4');payload[:,1016:1019]=0xffffffff
  for v in range(n):
   payload[v//3,1016+v%3]=v
   payload[v//3,(v%3)*264+200:(v%3)*264+264]=((np.arange(64)+v+1)%n if case!='duplicate_self' else np.full(64,v))
  source=cp.asarray(payload);inv=cp.arange(n,dtype='u4');q=cp.zeros(200,'f4');source_map.fill(-1);source_map[:len(payload)]=cp.arange(len(payload),dtype='i4')
  if case=='missing_page':source_map[0]=-1
  for modeid in range(4):
   for tensor in [0,1,3,4,5]:
    slots.fill(-1);flags.fill(0);pe.fill(0);state.fill(0);stamps.fill(0)
    fn((9,),(256,),(source,source_map,inv,q,cache,slots,flags,scores,pe,tasks,nav,best,state,stamps,trace,pt,pi,np.int32(n),np.int32(modeid),np.int32(16),np.int32(tensor),np.int32(1)))
    cp.cuda.runtime.deviceSynchronize();err=int(state[9].get());ans=list(map(int,cp.asnumpy(best[:int(state[10].get())]).astype('u4')))
    if case=='missing_page':assert err==13,(case,err)
    else:
     assert err==0,(case,err)
     expected=list(range(16)) if case=='ties_dense' else ([0,32,64,96] if modeid<2 else [0,1,2,30,31,32,63,64,65,96,97,98])
     assert ans==expected,(case,modeid,tensor,ans,expected)
    edge_results.append(dict(case=case,mode=modeid,tensor=tensor,error=err,answers=ans,pass_=True))
 (P/'edge_gates.json').write_text(json.dumps(edge_results,indent=2));guard();print('EDGE PASS',len(edge_results));sys.exit()
raise RuntimeError('edge-only runner')
