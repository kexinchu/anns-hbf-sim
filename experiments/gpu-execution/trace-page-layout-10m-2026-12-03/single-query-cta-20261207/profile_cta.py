import os,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;OLD=Path('/dev/shm/single-query-opt-kec-20261206');V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');ROOT=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
from trace_io import read_trace

def guard():
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 assert all('GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80' not in l or int(l.split(',')[1])==os.getpid() for l in text.splitlines()),text

def main():
 guard();import cupy as cp
 cp.get_default_memory_pool().set_limit(size=2<<30);mod=cp.RawModule(path=str(P/'queue.cubin'));old=cp.RawModule(path=str(OLD/'score.cubin'))
 rng=np.random.default_rng(202612069);records=rng.normal(size=(4096,264)).astype('f4');query=rng.normal(size=200).astype('f4');x=cp.asarray(records);q=cp.asarray(query);ids=rng.choice(10000000,4096,False).astype('u4');rows=cp.zeros(10000000,'u4');rows[cp.asarray(ids)]=cp.arange(4096,dtype='u4');out=cp.empty(10000000,'f4');credit=cp.zeros(1,'u4');err=cp.zeros(1,'u4');desc=cp.zeros((32,8),'u4');stream=cp.cuda.Stream(non_blocking=True)
 def fixture(p,n,state=2):
  a=np.zeros((32,8),'u4');counts=np.ones(p,dtype=int);left=n-p
  # deterministic mixed1/2/3 vector pages, tail included
  for i in range(left):counts[i%p]+=1
  pos=0
  for i,c in enumerate(counts):a[i,0]=state;a[i,1]=c;a[i,2:2+c]=ids[pos:pos+c];pos+=c
  desc.set(a);mod.get_function('reset_queue')((1,),(32,),());return a
 def call(p,split,fresh,fused,check=0):
  if fused:mod.get_function('fused')((p,),(128,),(x,q,desc,rows,out,credit,err,np.int32(split),np.int32(fresh),np.int32(check)))
  else:
   if fresh:mod.get_function('acquire')((1,),(32,),(desc,np.int32(p),err,np.int32(fresh),np.int32(check)))
   mod.get_function('score_only')((p,),(128,),(x,q,desc,rows,out))
   if fresh:mod.get_function('release')((1,),(32,),(desc,np.int32(p),credit,np.int32(split),np.int32(fresh)))
 def measure(fn):
  cp.cuda.get_current_stream().synchronize()
  with stream:
   fn();stream.synchronize();stream.begin_capture()
   for j in range(16):fn()
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();samples=[]
   for _ in range(5):
    a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*1000/16)
  return dict(us=float(np.median(samples)),samples_us=samples)

 observer=cp.cuda.Stream(non_blocking=True);worker=cp.cuda.Stream(non_blocking=True)
 stamp=cp.zeros(32,'u8');meta_ob=cp.zeros(3,'u8');tm_ob=cp.zeros(200002,'u8');mask=cp.zeros(1,'u4');profiles=[]
 fixture(32,96);mod.get_function('observe_cost')((1,),(32,),(desc,tm_ob,mask,np.int32(200000)));rt=tm_ob.get();ratio=float(rt[-2])/float(rt[-1])
 fixture(1,3);credit.fill(31);err.fill(0);call(1,0,1,1,1);cp.cuda.get_current_stream().synchronize();assert int(err.get()[0])==0
 for split in [0,1]:
  for p in range(1,33):
   guard()
   for rep in range(16):
    fixture(p,3*p);credit.fill(32-p if not split else 32);err.fill(0);stamp.fill(0);cp.cuda.get_current_stream().synchronize()
    with observer:mod.get_function('observe_probe')((1,),(32,),(desc,np.int32(p),stamp,meta_ob,err))
    with worker:call(p,split,1,1,1)
    worker.synchronize();observer.synchronize();assert int(err.get()[0])==0 and int(credit.get()[0])==32
    profiles.append(dict(split=split,pages=p,rep=rep,cycles=stamp.get()[:p].tolist(),meta=meta_ob.get().tolist()))
   print('PROFILE',split,p,flush=True)
 (P/'nsys_samples.json').write_text(json.dumps(dict(ns_per_cycle=ratio,clock_cal_global_ns=int(rt[-2]),clock_cal_cycles=int(rt[-1]),samples=profiles),indent=2));guard()
if __name__=='__main__':main()
