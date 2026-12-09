import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OMP_WAIT_POLICY']='PASSIVE';os.environ['KMP_BLOCKTIME']='0'
import ctypes as C,json,time
from pathlib import Path
import numpy as np
import diskannpy
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';D=Path('/home/kexin/GPU-CPU-ANNS/data')
Q=np.array(np.memmap(D/'deep10m_heldout_queries.fbin','f4','r',offset=8,shape=(30000,96))[200:264]);frozen=json.loads((OUT/'calibration.json').read_text())['frozen']
lib=C.CDLL(str(ROOT/'aio_trace.so'));lib.trace_config.argtypes=[C.c_int,C.c_int];lib.trace_stats.argtypes=[C.c_void_p];lib.trace_save.argtypes=[C.c_char_p]
idx=diskannpy.StaticDiskIndex(os.environ['ANNS_INDEX_DIR'],num_threads=16,num_nodes_to_cache=100000,cache_mechanism=2,index_prefix='deep10m')
rows=[];refs={}
for rep in range(3):
 for w in [1,4,16]:
  for c in [1,16]:
   for on in ([0,1] if rep%2==0 else [1,0]):
    lib.trace_config(on,on);start=time.monotonic_ns();z=idx.batch_search(Q,10,frozen[str(w)],c,w);end=time.monotonic_ns();ids=z.identifiers.tolist()
    if w in refs:assert ids==refs[w]
    else:refs[w]=ids
    s=np.zeros(8,'u8');lib.trace_stats(s.ctypes.data)
    r=dict(repeat=rep,beam=w,concurrency=c,detail=on,start_ns=start,end_ns=end,qps=64e9/(end-start),stats=s.tolist())
    if on:
     p=OUT/f'detail_w{w}_c{c}_r{rep}.bin';assert lib.trace_save(str(p).encode())==0;r['file']=p.name
    rows.append(r)
(OUT/'detail_batch.json').write_text(json.dumps(rows));print('DETAIL_COMPLETE',flush=True)
