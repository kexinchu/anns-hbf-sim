"""IdleGPU-only FP32 stage calibration with independently heldout shapes/sequences."""
import os,subprocess,json,time,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;out=P/'gpu';out.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES']='1';os.environ['CUPY_CACHE_DIR']=str(P/'cupy_cache');os.environ['CUDA_CACHE_PATH']=str(P/'cuda_cache');os.environ['TMPDIR']=str(P/'tmp');(P/'tmp').mkdir(exist_ok=True)
def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines();foreign=[s for s in lines if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()]
 with (out/'guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),foreign=foreign))+'\n')
 if foreign:raise RuntimeError('GPU1 busy: '+str(foreign))
def main():
 guard();import cupy as cp
 src=(P/'kernels.cu').read_text()
 build=subprocess.run(['/usr/local/cuda/bin/nvcc','-std=c++17','-arch=sm_86','--fmad=false','--cubin',str(P/'kernels.cu'),'-o',str(P/'kernels.cubin')],capture_output=True,text=True)
 (out/'compiler.log').write_text(build.stdout+build.stderr);assert build.returncode==0,build.stderr
 mod=cp.RawModule(path=str(P/'kernels.cubin'))
 rng=np.random.default_rng(121004);base=np.memmap('/dev/shm/hbf_gemm25m_base.f32','f4',mode='r',shape=(25000000,200));records=np.zeros((4096,264),'f4');records[:,:200]=base[rng.choice(10000000,4096,False)]
 query=np.load('/home/kec23008/trace-page-layout-10m-2026-12-03/followup/queries.npy')[:8];qi=np.arange(4096,dtype='u4')%8;x=cp.asarray(records);q=cp.asarray(query);qids=cp.asarray(qi);slots_cpu=rng.choice(2**21,8192,replace=False).astype('u4');slots=cp.asarray(slots_cpu);scores=cp.zeros(2**21,'f4');sin=cp.asarray(rng.normal(size=2**21).astype('f4'));ids_cpu=rng.permutation(8192).astype('u4');ids=cp.asarray(ids_cpu);top=cp.zeros(8192,'u4');stream=cp.cuda.Stream(non_blocking=True)
 funcs={};proofs=[]
 def score_fn(name,n):
  kind,block=name.rsplit('_',1);block=int(block);f=mod.get_function('score_'+kind);count=n*32 if kind=='warp' else n
  return lambda:f(((count+block-1)//block,),(block,),(x,q,qids,slots,scores,np.int32(n)))
 def top_fn(name,n,k,values=sin):
  power=1<<(n-1).bit_length();kind,block=name.split('_');block=int(block)
  if kind=='bitonic':f=mod.get_function('bitonic');return lambda:f((1,),(block,),(values,ids,slots,top,np.int32(n),np.int32(k),np.int32(power)),shared_mem=power*8)
  items=max(1,power//block);f=mod.get_function(f'radix_{block}_{items}');return lambda:f((1,),(block,),(values,ids,slots,top,np.int32(n),np.int32(k)))
 score_names=['warp_128','warp_256','thread_128','thread_256'];top_names=['bitonic_128','bitonic_256','radix_128','radix_256']
 # Correctness comes before any timings, including ties, signed zero and infinities.
 for n in [1,3,24,117,345,1024]:
  for name in score_names:
   guard();score_fn(name,n)();cp.cuda.get_current_stream().synchronize();ref=(records[:n,:200].astype('f8')*query[qi[:n]].astype('f8')).sum(1);bound=np.abs(records[:n,:200].astype('f8')*query[qi[:n]].astype('f8')).sum(1)*2e-5+1e-7;assert (np.abs(cp.asnumpy(scores[slots[:n]])-ref)<=bound).all(),(name,n)
 for n in [17,96,117,257,677,1379,4096]:
  for pattern in ['random','ties','zeros','infinity']:
   vals=rng.normal(size=n).astype('f4') if pattern=='random' else rng.integers(-2,3,n).astype('f4')
   if pattern=='zeros':vals[:]=0;vals[::2]=-0.0
   if pattern=='infinity':vals[::7]=np.inf;vals[::11]=-np.inf
   sin[slots[:n]]=cp.asarray(vals);expected=ids_cpu[:n][np.lexsort((ids_cpu[:n],-vals))]
   for name in top_names:
    guard();top_fn(name,n,n)();cp.cuda.get_current_stream().synchronize();assert np.array_equal(cp.asnumpy(top[:n]),expected),(name,n,pattern);proofs.append((name,n,pattern))
 sin[:]=cp.asarray(rng.normal(size=2**21).astype('f4'))
 (out/'correctness.json').write_text(json.dumps(dict(pass_=True,score_cases=24,selection_cases=len(proofs),checks=proofs),indent=2));print('CORRECTNESS PASS',flush=True)
 def measure(fn):
  guard()
  with stream:
   fn();stream.synchronize();stream.begin_capture()
   for j in range(32):fn()
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();samples=[]
   for _ in range(7):
    a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*1e6/32)
  guard();return dict(ns=float(np.median(samples)),samples_ns=samples)
 fit=[]
 for n in [1,3,8,16,24,32,48,64,96,128,256,512,1024]:
  for name in score_names:fit.append(dict(kind='S',kernel=name,n=n,**measure(score_fn(name,n))))
 for n in [32,64,128,256,512,1024,2048,4096]:
  for name in top_names:fit.append(dict(kind='M',kernel=name,n=n,k=min(256,n),**measure(top_fn(name,n,min(256,n)))))
 (out/'fit.json').write_text(json.dumps(fit,indent=2));print('FIT COMPLETE',flush=True)
 def predict(kind,name,n):
  rows=sorted([r for r in fit if r['kind']==kind and r['kernel']==name],key=lambda r:r['n'])
  if kind=='M':n=1<<(n-1).bit_length()
  return float(np.interp(n,[r['n'] for r in rows],[r['ns'] for r in rows]))
 validation=[]
 for n in [2,7,13,37,79,117,213,345,677]:
  for name in score_names:
   actual=measure(score_fn(name,n));pred=predict('S',name,n);validation.append(dict(kind='S',kernel=name,n=n,predicted_ns=pred,error=abs(pred/actual['ns']-1),**actual))
 for n in [57,117,213,345,677,1379,2753]:
  for name in top_names:
   k=min(n,87);actual=measure(top_fn(name,n,k));pred=predict('M',name,n);validation.append(dict(kind='M',kernel=name,n=n,k=k,predicted_ns=pred,error=abs(pred/actual['ns']-1),**actual))
 # Selection uses fit only; no fitting to the following compositions.
 pipeline=[]
 qids.fill(0) # heldout composition is one query, distinct from fit mixed-query shapes
 for n in [37,79,117,213,345,677]:
  sn=min(score_names,key=lambda s:predict('S',s,n));mn=min(top_names,key=lambda s:predict('M',s,n));sf=score_fn(sn,n);mf=top_fn(mn,n,min(n,87),scores)
  def seq():sf();mf()
  actual=measure(seq);pred=predict('S',sn,n)+predict('M',mn,n);pipeline.append(dict(n=n,score=sn,top=mn,predicted_ns=pred,error=abs(pred/actual['ns']-1),**actual))
 groups={}
 for kind,names in [('S',score_names),('M',top_names)]:
  for name in names:
   errors=[r['error'] for r in validation if r['kind']==kind and r['kernel']==name];groups[kind+':'+name]=dict(median=float(np.median(errors)),max=max(errors),accepted=bool(np.median(errors)<=.1 and max(errors)<=.2))
 pe=[r['error'] for r in pipeline];pa=bool(np.median(pe)<=.1 and max(pe)<=.2)
 report=dict(groups=groups,pipeline_accepted=pa,pipeline_median_error=float(np.median(pe)),pipeline_max_error=max(pe),validation=validation,pipeline=pipeline,source_sha256=hashlib.sha256(src.encode()).hexdigest(),scope='warmed device-resident FP32 stages and composed score+selection CUDA graph; NOT native search/HBF validation',hardware_search_accepted=False)
 (out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['validation','pipeline']},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:(out/'FAILED.json').write_text(json.dumps(dict(error=repr(e))));raise
