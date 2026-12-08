"""Independent three-stage validation; computed slots and candidate slots differ."""
import json,os
import numpy as np
from gpu_calibrate import P,out,guard

def main():
 guard();import cupy as cp
 fit=json.loads((out/'fit.json').read_text());stage=json.loads((out/'validation.json').read_text());assert stage['pipeline_accepted']
 module=cp.RawModule(path=str(P/'kernels.cubin'))
 control=cp.RawKernel(r'''extern "C" __global__ void control(const unsigned* adj,const unsigned char* seen,unsigned* marker,unsigned* result,int n,unsigned epoch){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){unsigned v=adj[i];result[i]=!seen[v]&&atomicExch(marker+v,epoch)!=epoch?v:0xffffffffu;}}''','control',options=('--std=c++17',))
 rng=np.random.default_rng(42024);records=rng.normal(size=(2048,264)).astype('f4');query=rng.normal(size=(8,200)).astype('f4');records[1,:200]=query[0]*10000 # best computed node deliberately excluded from navigation
 x=cp.asarray(records);q=cp.asarray(query);qid=cp.zeros(2048,'u4');slots_cpu=rng.choice(2**21,8192,False).astype('u4');slots=cp.asarray(slots_cpu[:2048]);cache=cp.asarray(rng.normal(size=2**21).astype('f4'));nodeids_cpu=rng.permutation(8192).astype('u4');nodeids=cp.asarray(nodeids_cpu);output=cp.zeros(8192,'u4');adj=cp.asarray(rng.integers(0,10000000,8192,dtype='u4'));seen=cp.zeros(10000000,'u1');marker=cp.zeros(10000000,'u4');cout=cp.zeros(8192,'u4');stream=cp.cuda.Stream(non_blocking=True)
 def cf(n,epoch):control(((n+127)//128,),(128,),(adj,seen,marker,cout,np.int32(n),np.uint32(epoch)))
 marker.fill(0);cf(4096,1);got=cp.asnumpy(cout[:4096]);assert set(map(int,got[got!=2**32-1]))==set(map(int,cp.asnumpy(adj[:4096])))
 def measure(fn):
  guard()
  with stream:
   fn(99);stream.synchronize();stream.begin_capture()
   for j in range(32):fn(j+1)
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();samples=[]
   for _ in range(7):
    a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*1e6/32)
  guard();return dict(ns=float(np.median(samples)),samples_ns=samples)
 cfit=[dict(n=n,**measure(lambda epoch,n=n:cf(n,epoch))) for n in [1,64,128,256,512,1024,2048,4096]]
 def cpred(n):return float(np.interp(n,[r['n'] for r in cfit],[r['ns'] for r in cfit]))
 cv=[]
 for n in [96,192,384,768,1536]:
  actual=measure(lambda epoch,n=n:cf(n,epoch));pred=cpred(n);cv.append(dict(n=n,predicted_ns=pred,error=abs(pred/actual['ns']-1),**actual))
 def pred(kind,kernel,n):
  rows=sorted([r for r in fit if r['kind']==kind and r['kernel']==kernel],key=lambda r:r['n']);n=(1<<(n-1).bit_length()) if kind=='M' else n
  return float(np.interp(n,[r['n'] for r in rows],[r['ns'] for r in rows]))
 accepted={kind:sorted({r['kernel'] for r in fit if r['kind']==kind and stage['groups'][kind+':'+r['kernel']]['accepted']}) for kind in ['S','M']};assert all(accepted.values())
 pipeline=[]
 for ns,nm,nc in [(19,57,96),(53,117,192),(91,213,384),(173,345,768),(321,677,1536)]:
  sn=min(accepted['S'],key=lambda k:pred('S',k,ns));mn=min(accepted['M'],key=lambda k:pred('M',k,nm));kind,block=sn.split('_');block=int(block);sf=module.get_function('score_'+kind);threads=ns*32 if kind=='warp' else ns
  # Only half of freshly computed nodes are admitted; remaining inputs are older cached candidates.
  eligible=list(range(0,ns,2));old=slots_cpu[2048:2048+nm-len(eligible)];navslots=cp.asarray(np.concatenate([slots_cpu[eligible],old]).astype('u4'));navids=cp.asarray(np.concatenate([nodeids_cpu[eligible],nodeids_cpu[2048:2048+nm-len(eligible)]]));power=1<<(nm-1).bit_length();kind,mb=mn.split('_');mb=int(mb);k=min(87,nm)
  if kind=='bitonic':mf=module.get_function('bitonic');ma=(cache,navids,navslots,output,np.int32(nm),np.int32(k),np.int32(power));shared=power*8
  else:mf=module.get_function(f'radix_{mb}_{max(1,power//mb)}');ma=(cache,navids,navslots,output,np.int32(nm),np.int32(k));shared=0
  def seq(epoch):cf(nc,epoch);sf(((threads+block-1)//block,),(block,),(x,q,qid,slots,cache,np.int32(ns)));mf((1,),(mb,),ma,shared_mem=shared)
  actual=measure(seq);values=cp.asnumpy(cache[navslots]);ids=cp.asnumpy(navids);expected=ids[np.lexsort((ids,-values))][:k];assert np.array_equal(cp.asnumpy(output[:k]),expected);assert nodeids_cpu[1] not in cp.asnumpy(output[:k])
  predicted=cpred(nc)+pred('S',sn,ns)+pred('M',mn,nm);pipeline.append(dict(scored=ns,candidates=nm,edges=nc,score_kernel=sn,top_kernel=mn,predicted_ns=predicted,error=abs(predicted/actual['ns']-1),**actual))
 def verdict(rows):errors=[r['error'] for r in rows];return dict(median=float(np.median(errors)),max=max(errors),accepted=bool(np.median(errors)<=.1 and max(errors)<=.2))
 result=dict(control_fit=cfit,control_validation=cv,control_gate=verdict(cv),pipeline=pipeline,pipeline_gate=verdict(pipeline),scope='warm resident cache scatter/gather + separate navigation subset + graph-control stage; not native HBF/search end-to-end')
 (out/'control_pipeline.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k.endswith('gate')},indent=2))
if __name__=='__main__':main()
