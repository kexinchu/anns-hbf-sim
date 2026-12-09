import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ctypes as C,json,time,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
source=Path('/home/kexin/anns-operation-screen-20261118/source/native_io.so')
lib=C.CDLL(str(source))
SF='pages hits extents read_bytes start_ns done_ns error events_written cache_entries cache_capacity'.split()
class Stats(C.Structure):_fields_=[(s,C.c_uint64) for s in SF]
lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int];lib.io_create_ex.restype=C.c_void_p
lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(Stats),C.c_void_p,C.c_size_t];lib.io_read.restype=C.c_int
lib.io_destroy.argtypes=[C.c_void_p]
raw=b'/home/kexin/DAC-2027/data/sift/index/sift_vectors.bin';ctx=lib.io_create_ex(raw,raw,32,0,2,32);assert ctx
z=np.load(ROOT/'selected_reads.npz');data=np.load(ROOT/'index_arrays.npz');Q=data['queries'];GT=data['gt']
X=np.memmap(raw.decode(),'f4','r',offset=8,shape=(1000000,128));buf=np.empty((4096,4096),'u1');buf.fill(0)
def pageids(ids):
 off=8+ids*512;return np.unique(np.r_[off//4096,(off+511)//4096]).astype('u8')
rows=[];policies=['static_256','no_feedback_256','exact_feedback32_256'];start=time.time()
try:
 for rep in range(3):
  for qi in range(128,256):
   for name in np.roll(policies,(rep+qi)%3):
    ids=z[f'{name}_q{qi}'];p=pageids(ids);stages=[p]
    if name.startswith('exact'):
     pilot=pageids(z[f'pilot_q{qi}']);stages=[pilot,np.setdiff1d(p,pilot)]
    pages={};stat=[];t0=time.perf_counter_ns()
    for keys in stages:
     if not len(keys):continue
     s=Stats();rc=lib.io_read(ctx,keys.ctypes.data,len(keys),buf.ctypes.data,0,64,C.byref(s),None,0)
     assert rc==0 and s.error==0,(qi,name,rc,s.error)
     for i,key in enumerate(keys):pages[int(key)]=buf[i].copy()
     stat.append({k:int(getattr(s,k)) for k in SF})
    io_done=time.perf_counter_ns();vectors=np.empty((len(ids),128),'f4')
    for i,id in enumerate(ids):
     off=8+int(id)*512;page,within=divmod(off,4096)
     r=pages[page][within:within+512].tobytes()
     if len(r)<512:r+=pages[page+1][:(512-len(r))].tobytes()
     vectors[i]=np.frombuffer(r,'f4')
    assert np.array_equal(vectors,X[ids])
    dd=np.sum((vectors-Q[qi])**2,axis=1);winner=ids[np.lexsort((ids,dd))[:10]]
    rows.append(dict(repetition=rep,qid=qi,policy=str(name),read_plus_page_copy_ms=(io_done-t0)/1e6,native_io_ms=sum((s['done_ns']-s['start_ns'])/1e6 for s in stat),
      pages=sum(s['pages'] for s in stat),bytes=sum(s['read_bytes'] for s in stat),stages=stat,recall=float(np.isin(winner,GT[qi]).sum()/10),ids=winner.tolist()))
   if qi%32==0:print('progress',rep,qi,time.time()-start,flush=True)
finally:lib.io_destroy(ctx)
result=dict(scope='actual O_DIRECT read replay, fixed chosen demands; pilot stage completed before later read stage; excludes ADC, model and feedback CPU costs; NOT end-to-end ANNS',
 depth_total=32,effective_single_file_depth=16,cache_bytes=0,gap_pages=0,raw_file=raw.decode(),backend_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=rows)
(ROOT/'io_summary.json').write_text(json.dumps(result,indent=2));print('complete',time.time()-start,flush=True)
