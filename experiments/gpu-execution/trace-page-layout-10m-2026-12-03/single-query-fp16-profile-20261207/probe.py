import os,json,subprocess,sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent
os.environ.update(CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
from trace_io import read_trace
uuid='GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80'
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 for l in s.splitlines():
  u,p=l.split(',');assert u.strip()!=uuid or int(p)==os.getpid(),s
 return s
guard()
import cupy as cp
import ctypes
cudart=ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
cudart.cudaEventRecordWithFlags.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint]
def record(e,s):
 assert cudart.cudaEventRecordWithFlags(e.ptr,s.ptr,1)==0
R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');V=Path('/dev/shm/trace-page-layout-latency-v2-20261204')
m=json.loads((R/'inputs.json').read_text());X=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200));f=json.loads((V/'data/frozen.json').read_text());q=np.load(R/'followup/queries.npy')[4096+f['test_qids'][0]].astype('f4');t=read_trace(V/'data/test/B_w16/0000.bin');perm=np.load(R/'layout_graph_bnp.npz')['perm'];inv=np.load(V/'data/graph_bnp.inv') if False else None
pages=sorted({int(p) for w in t['waves'] for p in w['fresh']});nodes=np.concatenate([perm[p*3:p*3+3] for p in pages]);rowmap={int(v):i for i,v in enumerate(nodes)}
x=X[nodes].copy();npages=len(pages);f32=np.zeros((npages,1024),'f4');f16=np.zeros((npages,2048),'f2')
for lane in range(3):f32[:,lane*264:lane*264+200]=x[lane::3];f16[:,lane*528:lane*528+200]=x[lane::3]
x32=cp.asarray(f32);x16=cp.asarray(f16);q32=cp.asarray(q);q16=cp.asarray(q.astype('f2'));b=np.zeros((208,16),'f2');b[:200,:]=q[:,None];bg=cp.asarray(b)
mod=cp.RawModule(path=str(P/'kernels.cubin'));out=cp.empty(65536,'f4');a=cp.empty((65536,208),'f2');evict=cp.zeros(32<<20,'u1')
def calls(ids):
 n=len(ids);ig=cp.asarray(ids,dtype='u4')
 return {'fp32':lambda:mod.get_function('fp32')(((n+3)//4,),(128,),(x32,q32,ig,out,np.int32(n))), 'fp16':lambda:mod.get_function('fp16')(((n+3)//4,),(128,),(x16,q16,ig,out,np.int32(n))), 'tensor_fused':lambda:mod.get_function('tensor_fused')(((n+63)//64,),(128,),(x16,bg,ig,out,np.int32(n))), 'tensor_staged':lambda:mod.get_function('tensor_staged')(((n+15)//16,),(32,),(x16,bg,ig,out,np.int32(n))), 'tensor_coop':lambda:mod.get_function('tensor_coop')(((n+15)//16,),(256,),(x16,bg,ig,out,np.int32(n))), 'pack':lambda:mod.get_function('pack')(((((n+15)//16)*16*208+255)//256,),(256,),(x16,ig,a,np.int32(n))), 'tensor_packed':lambda:mod.get_function('tensor_packed')(((n+63)//64,),(128,),(a,bg,out,np.int32(n)))}
# Actual first 96 candidates from one nontrivial B query wave; larger panel is a scaling control.
w=next(w for w in t['waves'] if len(w['ids'])>=96);actual=np.array([rowmap[int(v)] for v in w['ids'][:96]],'u4');panels={96:actual,4096:np.arange(min(4096,len(x)),dtype='u4')}
if '--profile' in sys.argv:
 for n,ids in panels.items():
  fs=calls(ids)
  for name in ['fp32','fp16','tensor_fused','tensor_staged','tensor_coop','pack','tensor_packed']:fs[name]();cp.cuda.runtime.deviceSynchronize()
 print('PROFILE_DONE');sys.exit()
checks=[]
for n in [1,3,15,16,17,63,64,65,96,193,4096]:
 ids=np.arange(n,dtype='u4')%len(x);fs=calls(ids);ref=x[ids].astype('f8')@q.astype('f8');halfref=x[ids].astype('f2').astype('f8')@q.astype('f2').astype('f8');bound=64*np.finfo('f4').eps*(abs(x[ids].astype('f2').astype('f8'))@abs(q.astype('f2').astype('f8')))+1e-7
 for name in ['fp32','fp16','tensor_fused','tensor_staged','tensor_coop','tensor_packed']:
  if name=='tensor_packed':fs['pack']()
  fs[name]();val=cp.asnumpy(out[:n]);target=ref if name=='fp32' else halfref
  assert np.isfinite(val).all();assert np.all(abs(val-target)<=bound),(n,name,np.max(abs(val-target)))
  checks.append(dict(n=n,kernel=name,max_abs_error_fp32_reference=float(np.max(abs(val-ref))),max_abs_error_input_precision_reference=float(np.max(abs(val-target)))))
(P/'correctness.json').write_text(json.dumps(checks,indent=2))
results=[]
for panel,ids in panels.items():
 fs=calls(ids);fs['pack']();cp.cuda.runtime.deviceSynchronize()
 def both():fs['pack']();fs['tensor_packed']()
 fs['pack_plus_tensor']=both
 for name in ['fp32','fp16','tensor_fused','tensor_staged','tensor_coop','pack','tensor_packed','pack_plus_tensor']:
  guard();fn=fs[name];stream=cp.cuda.Stream(non_blocking=True)
  with stream:
   fn();stream.synchronize()
   for cold in [False,True]:
    samples=[]
    start=cp.cuda.Event();end=cp.cuda.Event();stream.begin_capture()
    if cold:evict.fill(1)
    record(start,stream);fn();record(end,stream);graph=stream.end_capture()
    for rep in range(31):
     graph.launch(stream);stream.synchronize();samples.append(cp.cuda.get_elapsed_time(start,end)*1000)
    results.append(dict(n=len(ids),kernel=name,cache='eviction-conditioned' if cold else 'warm',median_us=float(np.median(samples)),p10_us=float(np.percentile(samples,10)),p90_us=float(np.percentile(samples,90)),samples_us=samples))
(P/'timing.json').write_text(json.dumps(results,indent=2));(P/'fixture.json').write_text(json.dumps(dict(query_index=int(f['test_qids'][0]),pages=npages,page_bytes=4096,nodes=len(nodes),resident_each_precision_bytes=f32.nbytes,source='B_w16 query0 first96 candidates of first eligible wave; 4096 is scaling control',fp16_slots='same 1056 byte slot and 4096 byte page; neighbors not consumed by score kernels',scope='resident GPU scoring, not HBF/query latency'),indent=2));guard();print('PASS',len(checks),len(results))
