import os,json,subprocess,time,heapq,hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent/'sparse_state';P.mkdir(exist_ok=True)
os.environ.update(CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
from trace_io import read_trace
V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 for l in s.splitlines():
  uuid,pid=l.split(',');assert uuid.strip()!='GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80' or int(pid)==os.getpid(),s
 return s
def main():
 guard();import cupy as cp
 cp.get_default_memory_pool().set_limit(size=2<<30)
 mod=cp.RawModule(path=str(P/'score.cubin'));sortmod=cp.RawModule(path=str(V/'kernels.cubin'))
 m=json.loads((R/'inputs.json').read_text());X=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200));G=np.memmap(m['graph'],'u4',mode='r',shape=(10000000,64));qs=np.load(R/'followup/queries.npy');frozen=json.loads((V/'data/frozen.json').read_text());gt=np.load(V/'data/gt_test8.npy')
 rows_gpu=cp.empty(10000000,'u4');out=cp.empty(10000000,'f4');ids_gpu=cp.empty(32768,'u4');qgpu=cp.empty(200,'f4');stream=cp.cuda.Stream(non_blocking=True)
 def measure(fn):
  cp.cuda.get_current_stream().synchronize()
  with stream:
   fn();stream.synchronize();stream.begin_capture()
   for _ in range(32):fn()
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();samples=[]
   for _ in range(7):
    a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*1000/32)
  return float(np.median(samples))
 # Numerical edge cases and bitwise matching before timing.
 rng=np.random.default_rng(61206);rec=rng.normal(size=(4096,264)).astype('f4');rec[0]=0;rec[1]=rec[2];query=rng.normal(size=200).astype('f4');xgpu=cp.asarray(rec);qgpu.set(query);testids=cp.asarray(rng.choice(10000000,4096,replace=False).astype('u4'));rows_gpu[testids]=cp.arange(4096,dtype='u4');ids_gpu[:4096]=testids
 checks=[]
 def launch(kind,n):mod.get_function('score_'+kind)(((n+3)//4 if kind=='warp' else n,),(128,),(xgpu,qgpu,ids_gpu,rows_gpu,out,np.int32(n)))
 for n in [1,2,3,4,7,24,95,96,127,128,193,511,4096]:
  launch('warp',n);a=cp.asnumpy(out[testids[:n]]);launch('cta',n);b=cp.asnumpy(out[testids[:n]]);assert np.array_equal(a.view('u4'),b.view('u4'))
  ref=rec[:n,:200].astype('f8')@query.astype('f8');bound=64*np.finfo('f4').eps*np.sum(abs(rec[:n,:200].astype('f8')*query),axis=1);assert np.all(abs(a-ref)<=bound+1e-9);checks.append(n)
 (P/'gpu_gate.json').write_text(json.dumps(dict(pass_=True,bitwise_shapes=checks,fp64_error_bound=True)))
 # Same GPU, kernels, and measurement boundaries for both methods; cost per exact n.
 fit=[]
 for kind in ['warp','cta']:
  guard()
  for n in range(1,97):fit.append(dict(kind=kind,n=n,us=measure(lambda:launch(kind,n))))
 # Shared merge dispatcher and control stage; FP32 score/id total order.
 nav=cp.arange(4096,dtype='u4');dest=cp.empty(4096,'u4');out[:4096]=cp.asarray(rng.normal(size=4096).astype('f4'));merges=[]
 for power in [32,64,128,256,512,1024,2048,4096]:
  opts=[]
  for name in ['bitonic','radix']:
   if name=='bitonic':fn=sortmod.get_function('bitonic');args=(out,nav,nav,dest,np.int32(power),np.int32(power),np.int32(power));sm=power*8
   else:fn=sortmod.get_function('radix_128_'+str(max(1,power//128)));args=(out,nav,nav,dest,np.int32(power),np.int32(power));sm=0
   call=lambda:fn((1,),(128,),args,shared_mem=sm)
   us=measure(call);call();values=cp.asnumpy(out[:power]);expected=np.lexsort((np.arange(power),-values));assert np.array_equal(cp.asnumpy(dest[:power]),expected);opts.append((us,name))
  us,name=min(opts);merges.append(dict(n=power,us=us,kernel=name))
 control=cp.RawKernel('extern "C" __global__ void ctrl(const unsigned* adj,const unsigned char* seen,unsigned* mark,unsigned* result,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){unsigned v=adj[i];result[i]=!seen[v]&&atomicExch(mark+v,1)!=1?v:0xffffffffu;}}','ctrl')
 seen=cp.zeros(10000000,'u1');mark=cp.zeros(10000000,'u4');adj=cp.asarray(rng.integers(10000000,size=4096,dtype='u4'));controls=[]
 for n in [1,64,128,256,512,1024,2048,4096]:controls.append(dict(n=n,us=measure(lambda:control(((n+127)//128,),(128,),(adj,seen,mark,dest,np.int32(n))))))
 (P/'calibration.json').write_text(json.dumps(dict(scores=fit,merges=merges,controls=controls,scope='warm CUDA Graph stage timing, conditional costs not full native search calibration'),indent=2))
 for kind in ['warp','cta']:
  text=''.join(f"S {r['n']} {int(np.ceil(r['us']*1e6))}\n" for r in fit if r['kind']==kind)
  text+=''.join(f"M {r['n']} {int(np.ceil(r['us']*1e6))}\n" for r in merges)+''.join(f"C {r['n']} {int(np.ceil(r['us']*1e6))}\n" for r in controls)
  (P/f'cost_{kind}.txt').write_text(text)
 guard();print('SPARSE CALIBRATION COMPLETE',flush=True);return
 # Actual dynamic host-controller + GPU score search; resident backing is explicitly not HBF.
 results=[];datasets=[]
 for mode in ['A','Ac','B','C']:
  z=np.load(R/('layout_train_paths.npz' if mode=='C' else 'layout_graph_bnp.npz'));perm=z['perm'];inv=z['inv']
  for qi in range(2):
   guard();tag=mode+'_w16';t=read_trace(V/'data/test'/tag/f'{qi:04}.bin');query=qs[4096+frozen['test_qids'][qi]]
   pages=sorted({int(p) for w in t['waves'] for p in w['fresh']});allids=np.concatenate([perm[p*3:min(m['N'],p*3+3)] for p in pages]);rowmap=np.full(m['N'],2**32-1,'u4');rowmap[allids]=np.arange(len(allids),dtype='u4')
   records=np.zeros((len(allids),264),'f4');records[:,:200]=X[allids];records[:,200:]=G[allids].view('f4');xgpu=cp.asarray(records);rows_gpu.set(rowmap);qgpu.set(query);cp.cuda.get_current_stream().synchronize()
   def search(kind,verify=False):
    cache={};discovered=set();expanded=set();loaded=set();front=[];best=[];waves=[];requests=[];score_us=0;start=time.perf_counter_ns()
    def fetch(parents,required):
     nonlocal score_us
     required=sorted(set(required));fresh=[]
     for v in required:
      p=int(inv[v])//3
      if p not in loaded:loaded.add(p);fresh.append(p)
     requests.append(dict(epoch=len(waves),issued_us=(time.perf_counter_ns()-start)/1000,pages=len(fresh)))
     nav=[v for v in required if v not in discovered];computed=[]
     if mode=='Ac':computed=[int(v) for p in sorted(fresh) for v in perm[p*3:min(m['N'],p*3+3)] if int(v) not in cache]
     if mode in ['B','C']:
      navset=set(nav);nav+= [int(v) for p in sorted(fresh) for v in perm[p*3:min(m['N'],p*3+3)] if int(v) not in discovered and int(v) not in navset]
     computed=list(dict.fromkeys(computed+[v for v in nav if v not in cache]));groups={}
     for v in computed:assert rowmap[v]!=2**32-1,'new path outside resident fixture';groups.setdefault(int(inv[v])//3,[]).append(v)
     pp=list(groups)
     for j in range(0,len(pp),32):
      ids=np.array([v for p in pp[j:j+32] for v in groups[p]],'u4');n=len(ids);ids_gpu[:n].set(ids)
      a=cp.cuda.Event();b=cp.cuda.Event();a.record();launch(kind,n);b.record();b.synchronize();score_us+=cp.cuda.get_elapsed_time(a,b)*1000
      vals=cp.asnumpy(out[ids_gpu[:n]]);cache.update(zip(map(int,ids),map(float,vals)))
     for v in nav:
      discovered.add(v);pair=(-cache[v],v)
      if len(best)<t['L'] or pair<best[-1]:best.append(pair);best.sort();del best[t['L']:];heapq.heappush(front,pair)
     waves.append(dict(parents=list(parents),required=required,fresh=fresh,nav=nav,ids=computed))
    fetch([],list(range(0,m['N'],m['N']//4)))
    while front:
     parents=[]
     while len(parents)<16 and front:
      if len(best)==t['L'] and front[0]>best[-1]:front.clear();break
      _,v=heapq.heappop(front)
      if v not in expanded:expanded.add(v);parents.append(v)
     if not parents:break
     fetch(parents,[int(v) for p in parents for v in G[p] if int(v)<m['N'] and int(v) not in discovered])
    cp.cuda.get_current_stream().synchronize();wall=(time.perf_counter_ns()-start)/1000;answers=[v for _,v in best[:10]]
    if verify:
     assert answers==list(t['answers']),(mode,qi,'answer')
     assert len(waves)==len(t['waves']),(mode,qi,'waves')
     for wa,wb in zip(waves,t['waves']):
      for key in ['parents','required','nav']:assert wa[key]==list(wb[key]),(mode,qi,key)
      for key in ['fresh','ids']:assert set(wa[key])==set(map(int,wb[key])),(mode,qi,key)
    return dict(wall_us=wall,score_event_us=score_us,requests=requests,answers=answers,pages=len(loaded),scores=len(cache),path_sha256=hashlib.sha256(json.dumps(waves,sort_keys=True).encode()).hexdigest(),recall=len(set(answers)&set(map(int,gt[qi])))/10)
   a=search('warp',True);b=search('cta',True);assert a['path_sha256']==b['path_sha256']
   for repeat in range(5):
    for kind in (['warp','cta'] if repeat%2==0 else ['cta','warp']):
     guard();row=search(kind);guard();assert row['path_sha256']==a['path_sha256'];results.append(dict(mode=mode,query=qi,kernel=kind,repeat=repeat,**row))
   datasets.append(dict(mode=mode,query=qi,L=t['L'],resident_backing_bytes=records.nbytes,paths_match_scalar_reference=True))
   (P/'resident_results.json').write_text(json.dumps(dict(results=results,datasets=datasets,scope='dynamic host navigation + GPU scoring; preloaded resident page backing; not physical HBF'),indent=2));print('RESIDENT PASS',mode,qi,flush=True)
 guard();(P/'GPU_COMPLETE.json').write_text(json.dumps(dict(pass_=True,cases=len(datasets),timings=len(results),allocated_pool_bytes=cp.get_default_memory_pool().total_bytes())))
if __name__=='__main__':main()
