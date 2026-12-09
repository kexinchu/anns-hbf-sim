import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE';os.environ['KMP_BLOCKTIME']='0'
import ctypes as C,json,time,random,hashlib,resource
from pathlib import Path
import numpy as np
import diskannpy
ROOT=Path(__file__).resolve().parent;D=Path('/home/kexin/GPU-CPU-ANNS/data');OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
lib=C.CDLL(str(ROOT/'aio_trace.so'));lib.trace_config.argtypes=[C.c_int,C.c_int];lib.trace_qid.argtypes=[C.c_uint64];lib.trace_stats.argtypes=[C.c_void_p];lib.trace_save.argtypes=[C.c_char_p]
def stats():
 a=np.zeros(8,'u8');lib.trace_stats(a.ctypes.data);return dict(zip(['requests','bytes','wait_ns_sum','submit_ns_sum','submit_calls','observed_peak_outstanding','outstanding_end','trace_events'],map(int,a)))
Q=np.array(np.memmap(D/'deep10m_heldout_queries.fbin','f4','r',offset=8,shape=(30000,96))[:1000]);GT=np.load(D/'deep10m_truth_heldout.npz')['ids'][:1000,:10]
assert GT.shape==(1000,10)
INDEX=Path(os.environ.get('ANNS_INDEX_DIR',str(D/'motivation_service/diskann')))
idx=diskannpy.StaticDiskIndex(str(INDEX),num_threads=16,num_nodes_to_cache=100000,cache_mechanism=2,index_prefix='deep10m')
def recall(ids,gt):return float(np.mean([np.isin(x,g).sum()/10 for x,g in zip(ids,gt)]))
def run(qids,L,w,c,on=1):
 lib.trace_config(on,0);begin=time.monotonic_ns();cpu=time.process_time_ns();z=idx.batch_search(Q[qids],10,L,c,w);end=time.monotonic_ns();ss=stats();assert ss['outstanding_end']==0
 return dict(L=L,beam=w,concurrency=c,seconds=(end-begin)/1e9,cpu_seconds=(time.process_time_ns()-cpu)/1e9,qps=len(qids)*1e9/(end-begin),recall=recall(z.identifiers,GT[qids]),stats=ss,ids=z.identifiers.tolist())
cal=[];frozen={}
for w in [1,2,4,8,16]:
 for L in [96,104,112,120,128,136,144,160,192,256]:
  r=run(np.arange(200),L,w,8);cal.append(r);print('cal',w,L,r['recall'],r['qps'],r['stats']['requests'],flush=True)
  assert r['stats']['requests']>0,'AIO interception failed'
  if r['recall']>=.95:frozen[w]=L;break
 assert w in frozen,'quality gate failed'
(OUT/'calibration.json').write_text(json.dumps(dict(rows=cal,frozen=frozen),indent=2))
rows=[];cases=[(w,c) for w in frozen for c in [1,2,4,8,16]]
for rep in range(3):
 random.Random(42+rep).shuffle(cases)
 for w,c in cases:
  r=run(np.arange(200,1000),frozen[w],w,c);r['repeat']=rep;rows.append(r);(OUT/'native_rows.json').write_text(json.dumps(rows));print('run',rep,w,c,r['recall'],r['qps'],r['stats']['requests'],flush=True)
# Counter overhead: disabled wrapper, counters, detailed tracing; equal outputs required.
over=[]
for rep in range(3):
 for w,c in [(1,1),(4,8),(16,16)]:
  for on in [0,1]:
   r=run(np.arange(200,1000),frozen[w],w,c,on);r.update(repeat=rep,instrumentation=on);over.append(r)
(OUT/'overhead.json').write_text(json.dumps(over))
traces=[]
for w,L in frozen.items():
 for qi in range(200,264):
  lib.trace_config(1,1);lib.trace_qid(qi);begin=time.monotonic_ns();z=idx.search(Q[qi],10,L,w);end=time.monotonic_ns();s=stats();assert s['outstanding_end']==0 and s['trace_events']==2*s['requests']
  path=OUT/f'w{w}_q{qi}.bin';assert lib.trace_save(str(path).encode())==0
  traces.append(dict(beam=w,L=L,qid=qi,begin_ns=begin,end_ns=end,recall=recall(z.identifiers[None,:],GT[qi:qi+1]),ids=z.identifiers.tolist(),stats=s))
(OUT/'serial_traces.json').write_text(json.dumps(traces))
manifest=dict(dataset='DEEP10M',queries='existing heldout0..999 reused from earlier studies',calibration=[0,199],test=[200,999],trace_queries=[200,263],cache_nodes=100000,max_contexts=16,query_dim=96,rss_max_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 index_dir=str(INDEX),inputs={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in INDEX.iterdir()},sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.suffix in ['.py','.cpp','.so']})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));print('COMPLETE',flush=True)
