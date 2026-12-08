import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OMP_WAIT_POLICY']='PASSIVE';os.environ['KMP_BLOCKTIME']='0'
import time,json,ctypes as C,concurrent.futures as F,multiprocessing as mp,resource
from pathlib import Path
import numpy as np
import diskannpy
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';D=Path('/home/kexin/GPU-CPU-ANNS/data')
def init():
 global idx,Q,GT,lib
 Q=np.array(np.memmap(D/'deep10m_heldout_queries.fbin','f4','r',offset=8,shape=(30000,96))[:1000]);GT=np.load(D/'deep10m_truth_heldout.npz')['ids'][:1000,:10]
 idx=diskannpy.StaticDiskIndex(os.environ.get('ANNS_INDEX_DIR',str(D/'motivation_service/diskann')),num_threads=2,num_nodes_to_cache=100000,cache_mechanism=2,index_prefix='deep10m')
 lib=C.CDLL(str(ROOT/'aio_trace.so'));lib.trace_config.argtypes=[C.c_int,C.c_int];lib.trace_stats.argtypes=[C.c_void_p]
def task(q,arrival,L,w):
 lib.trace_config(1,0);begin=time.monotonic();z=idx.search(Q[q],10,L,w);end=time.monotonic();s=np.zeros(8,'u8');lib.trace_stats(s.ctypes.data)
 return dict(qid=q,arrival=arrival,start=begin,end=end,response_ms=(end-arrival)*1000,service_ms=(end-begin)*1000,wait_ms=(begin-arrival)*1000,recall=float(np.isin(z.identifiers,GT[q]).sum()/10),ids=z.identifiers.tolist(),requests=int(s[0]),bytes=int(s[1]),pid=os.getpid(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 frozen=json.loads((OUT/'calibration.json').read_text())['frozen'];runs=[];caps={}
 with F.ProcessPoolExecutor(8,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  # Warm all workers, and exclude index loads from capacity/arrival trials.
  warm=[pool.submit(task,200+i%64,time.monotonic(),frozen['4'],4) for i in range(128)];[f.result() for f in warm]
  for w in [1,4,16]:
   t=time.monotonic();fs=[pool.submit(task,q,t,frozen[str(w)],w) for q in range(200,456)];rr=[f.result() for f in fs];caps[w]=256/(max(x['end'] for x in rr)-t)
  rates=[.5*min(caps.values()),.9*min(caps.values()),.9*max(caps.values())]
  for seed in [11,29]:
   for ri,rate in enumerate(rates):
    for w in np.roll([1,4,16],seed+ri):
     rng=np.random.default_rng(seed);ids=rng.choice(np.arange(456,1000),size=512,replace=False);arr=np.cumsum(rng.exponential(1/rate,512));base=time.monotonic()+.05;fs=[]
     for q,a in zip(ids,arr):
      at=base+float(a);left=at-time.monotonic()
      if left>0:time.sleep(left)
      fs.append(pool.submit(task,int(q),at,frozen[str(w)],int(w)))
     rr=[f.result() for f in fs];r=dict(seed=seed,beam=int(w),arrival_rate=rate,rate_index=ri,achieved_qps=512/(max(x['end'] for x in rr)-base),rows=rr)
     for metric in ['response_ms','service_ms','wait_ms']:r[metric]=dict(mean=float(np.mean([x[metric] for x in rr])),p95=float(np.quantile([x[metric] for x in rr],.95)),p99=float(np.quantile([x[metric] for x in rr],.99)))
     r['recall']=float(np.mean([x['recall'] for x in rr]));runs.append(r);print('service',seed,w,rate,r['achieved_qps'],r['response_ms'],flush=True)
     (OUT/'service.json').write_text(json.dumps(dict(scope='real Poisson arrival service; 8 persistent processes; fixed8 index copies and800000 cached nodes total; not memory-identical to shared-index batch sweep',capacity_probe=caps,runs=runs)))
 print('SERVICE_COMPLETE',flush=True)
