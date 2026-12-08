import ctypes as C,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
lib=C.CDLL('/home/kexin/anns-operation-screen-20261118/source/native_io.so')
fields='pages hits extents read_bytes start_ns done_ns error events_written cache_entries cache_capacity'.split()
class Stats(C.Structure):_fields_=[(k,C.c_uint64) for k in fields]
lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int];lib.io_create_ex.restype=C.c_void_p
lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(Stats),C.c_void_p,C.c_size_t];lib.io_read.restype=C.c_int
lib.io_destroy.argtypes=[C.c_void_p]
offset=[]
for path in OUT.glob('w4_q*.bin'):
 e=np.fromfile(path,'u8').reshape(-1,8);s=e[e[:,0]==1];assert np.all(s[:,5]==4096);offset.extend((s[:,4]//4096).tolist())
pages=np.unique(np.array(offset,'u8'));rng=np.random.default_rng(771);pages=np.sort(rng.choice(pages,min(4096,len(pages)),replace=False));buf=np.zeros((len(pages),4096),'u1')
raw=b'/data/anns-parallelism-gate-20261118/index/deep10m_disk.index';rows=[]
for depth in [2,8,32,128]:
 ctx=lib.io_create_ex(raw,raw,depth,0,2,depth);assert ctx
 try:
  for rep in range(4):
   s=Stats();t=time.monotonic_ns();rc=lib.io_read(ctx,pages.ctypes.data,len(pages),buf.ctypes.data,0,1,C.byref(s),None,0);end=time.monotonic_ns();assert rc==0 and s.error==0
   rows.append(dict(configured_depth=depth,effective_depth=depth//2,repeat=rep,requests=int(s.extents),bytes=int(s.read_bytes),seconds=(end-t)/1e9,iops=s.extents*1e9/(end-t),GBs=s.read_bytes/(end-t)))
 finally:lib.io_destroy(ctx)
(OUT/'storage_reference.json').write_text(json.dumps(dict(scope='standalone independent-page O_DIRECT io_uring reference using real search addresses; no graph dependencies or scoring; not an ANNS upper bound or device theoretical peak',rows=rows),indent=2));print('STORAGE_REFERENCE_COMPLETE',flush=True)
