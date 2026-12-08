import os,sys,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['CUPY_CACHE_DIR']=str(P/'cupy');os.environ['CUDA_CACHE_PATH']=str(P/'cuda');os.environ['TMPDIR']=str(P/'tmp');(P/'tmp').mkdir(exist_ok=True)
def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 if foreign:raise RuntimeError('GPU0 busy: '+str(foreign))
guard()
import cupy as cp,numpy as np
mod=cp.RawModule(path=str(P/'kernels.cubin'));rng=np.random.default_rng(61206)
a=rng.normal(size=(4096,264)).astype('f4');q=rng.normal(size=200).astype('f4');slot=rng.choice(10000000,4096,False).astype('u4')
x=cp.asarray(a);qu=cp.asarray(q);qi=cp.zeros(4096,'u4');slots=cp.asarray(slot);scores=cp.zeros(10000000,'f4');vals=rng.normal(size=10000000).astype('f4');sin=cp.asarray(vals);ids=cp.arange(4096,dtype='u4');out=cp.zeros(4096,'u4');evict=cp.zeros(64<<20,'u1');stream=cp.cuda.Stream(non_blocking=True)
props=cp.cuda.runtime.getDeviceProperties(0);meta={k:(v.decode() if isinstance(v,bytes) else v) for k,v in props.items() if k in ['name','multiProcessorCount','l2CacheSize','totalGlobalMem','major','minor','warpSize']};meta['synthetic_probe']=True;meta['single_query']=True;meta['state_bytes']=scores.nbytes;meta['not_full_search']=True
rows=[];resources={};profile='--profile' in sys.argv;counter='--counter' in sys.argv
if profile or counter:cp.cuda.runtime.profilerStart()
cases=[('score_warp',n) for n in ([96] if counter else [24,96,512,4096])]
if not counter:cases += [('bitonic',n) for n in [128,512,1024]]+[('radix',n) for n in [128,512,1024]]
for kind,n in cases:
 guard();k=min(128,n)
 if kind=='score_warp':
  fun=mod.get_function(kind);fn=lambda:fun(((n+3)//4,),(128,),(x,qu,qi,slots,scores,np.int32(n)))
 elif kind=='bitonic':
  fun=mod.get_function(kind);fn=lambda:fun((1,),(128,),(sin,ids,slots,out,np.int32(n),np.int32(k),np.int32(n)),shared_mem=n*8)
 else:
  fun=mod.get_function(f'radix_128_{max(1,n//128)}');fn=lambda:fun((1,),(128,),(sin,ids,slots,out,np.int32(n),np.int32(k)))
 resources[f'{kind}_{n}']=fun.attributes
 with stream:
  fn();stream.synchronize()
 if kind=='score_warp':
  got=cp.asnumpy(scores[slots[:n]]);ref=(a[:n,:200].astype('f8')*q.astype('f8')).sum(1);bound=np.abs(a[:n,:200].astype('f8')*q).sum(1)*2e-5+1e-7;assert (np.abs(got-ref)<=bound).all()
 else:assert np.array_equal(cp.asnumpy(out[:k]),np.lexsort((np.arange(n),-vals[slot[:n]]))[:k])
 if counter:continue
 for mode in ['warm_graph','eviction_conditioned_one']:
  times=[]
  with stream:
   if mode=='warm_graph':
    stream.begin_capture()
    for _ in range(32):fn()
    graph=stream.end_capture();graph.launch(stream);stream.synchronize()
   cp.cuda.nvtx.RangePush(f'{kind}_n{n}_{mode}')
   for _ in range(7):
    if mode!='warm_graph':evict.fill(1);stream.synchronize()
    b=cp.cuda.Event();e=cp.cuda.Event();b.record(stream)
    if mode=='warm_graph':graph.launch(stream)
    else:fn()
    e.record(stream);e.synchronize();times.append(cp.cuda.get_elapsed_time(b,e)*1000/(32 if mode=='warm_graph' else 1))
   cp.cuda.nvtx.RangePop()
  rows.append(dict(kernel=kind,n=n,mode=mode,median_us=float(np.median(times)),samples_us=times))
if profile or counter:cp.cuda.runtime.profilerStop()
meta.update(rows=rows,resources=resources,correctness_passed=True,cache_counters_measured=False,warning='eviction-conditioned one launch and warm32-kernel graph have different launch boundaries; cannot attribute their difference solely to cache misses; GPU0 differs from prior GPU1; no HBF, no graph navigation, synthetic input')
(P/('counter_probe.json' if counter else 'nsys_probe.json' if profile else 'baseline.json')).write_text(json.dumps(meta,indent=2));print('PASS',len(cases),'shapes')
