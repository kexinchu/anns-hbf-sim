import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OMP_WAIT_POLICY']='PASSIVE';os.environ['KMP_BLOCKTIME']='0'
import ctypes as C,json,time,random
from pathlib import Path
import numpy as np
import diskannpy
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';D=Path('/home/kexin/GPU-CPU-ANNS/data')
Q=np.array(np.memmap(D/'deep10m_heldout_queries.fbin','f4','r',offset=8,shape=(30000,96))[:1000]);GT=np.load(D/'deep10m_truth_heldout.npz')['ids'][:1000,:10]
lib=C.CDLL(str(ROOT/'aio_trace.so'));lib.trace_config.argtypes=[C.c_int,C.c_int];lib.trace_qid.argtypes=[C.c_uint64];lib.trace_stats.argtypes=[C.c_void_p];lib.trace_save.argtypes=[C.c_char_p]
idx=diskannpy.StaticDiskIndex(os.environ['ANNS_INDEX_DIR'],num_threads=16,num_nodes_to_cache=100000,cache_mechanism=2,index_prefix='deep10m')
def stats():
 s=np.zeros(8,'u8');lib.trace_stats(s.ctypes.data);return dict(zip(['requests','bytes','wait_ns_sum','submit_ns_sum','submit_calls','observed_peak_outstanding','outstanding_end','trace_events'],map(int,s)))
def rec(ids,g):return float(np.mean([np.isin(x,y).sum()/10 for x,y in zip(ids,g)]))
def run(q,L,w,c):
 lib.trace_config(1,0);t=time.monotonic_ns();z=idx.batch_search(Q[q],10,L,c,w);e=time.monotonic_ns()
 return dict(beam=w,L=L,concurrency=c,seconds=(e-t)/1e9,qps=len(q)*1e9/(e-t),recall=rec(z.identifiers,GT[q]),ids=z.identifiers.tolist(),stats=stats())
cal=[];frozen={}
for w in [32,64]:
 for L in [64,72,80,88,96,104,112,120,128,160]:
  r=run(np.arange(200),L,w,8);cal.append(r);print('cal',w,L,r['recall'],flush=True)
  if r['recall']>=.95:frozen[w]=L;break
 assert w in frozen
rows=[];cases=[(w,c) for w in [32,64] for c in [1,2,4,8,16]]
for rep in range(3):
 random.Random(72+rep).shuffle(cases)
 for w,c in cases:
  r=run(np.arange(200,1000),frozen[w],w,c);r['repeat']=rep;rows.append(r);print('run',rep,w,c,r['qps'],r['stats']['requests'],flush=True)
tr=[]
for w,L in frozen.items():
 for qi in range(200,264):
  lib.trace_config(1,1);lib.trace_qid(qi);t=time.monotonic_ns();z=idx.search(Q[qi],10,L,w);e=time.monotonic_ns();s=stats();assert s['trace_events']==2*s['requests'];assert lib.trace_save(str(OUT/f'w{w}_q{qi}.bin').encode())==0
  tr.append(dict(beam=w,L=L,qid=qi,begin_ns=t,end_ns=e,recall=rec(z.identifiers[None,:],GT[qi:qi+1]),ids=z.identifiers.tolist(),stats=s))
(OUT/'extended_width.json').write_text(json.dumps(dict(calibration=cal,frozen=frozen,rows=rows,traces=tr),indent=2));print('EXTENDED_COMPLETE',flush=True)
