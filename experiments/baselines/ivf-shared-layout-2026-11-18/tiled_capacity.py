import socket,json
from pathlib import Path
import numpy as np,cupy as cp
from tiled_select import TiledWorkspace
assert socket.gethostname()=='kexin-server';O=Path(__file__).parent/'resident6';tile=1048576;k=60000;ledger=[]
def snap(label):
 free,total=cp.cuda.runtime.memGetInfo();ledger.append(dict(label=label,free_bytes=free,total_bytes=total,pool_used=cp.get_default_memory_pool().used_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes()))
w=TiledWorkspace(tile,k);w.candidates.fill(cp.inf);w.candidates[k:].fill(1);w.offset.fill(0);w.run_step();cp.cuda.Device().synchronize();stream=cp.cuda.Stream(non_blocking=True)
with stream:stream.begin_capture();w.run_step();graph=stream.end_capture()
snap('compiled_graph_before_corpus');arrays={}
try:
 arrays['dummy_corpus']=cp.empty(8_000_000_000,'u1');snap('dummy8GB_allocated')
 for name,shape,dtype in [('globalmeta',(1048576,2),'u4'),('coarse',(2,1024,64),'f4'),('book',(8,256,16),'f4'),('lut',(317,8,256),'f4'),('querymeta',(317,4),'i8'),('blockprefix',317,'i4'),('input',3056,'u1')]:arrays[name]=cp.empty(shape,dtype)
 snap('all_allocated');w.reset();cp.cuda.Stream.null.synchronize()
 for offset in range(0,66964403,tile):
  with stream:w.candidates[k:].fill(1);w.offset.fill(offset);graph.launch(stream)
 stream.synchronize();assert np.array_equal(cp.asnumpy(w.ids),np.arange(k,dtype='i4'));snap('64tiles_replayed_with8GB_dummy');success=True;error=None
except cp.cuda.memory.OutOfMemoryError as e:success=False;error=str(e);snap('failed')
obj=dict(success=success,error=error,tile=tile,k=k,workspace_bytes=w.bytes,allocation_bytes={name:v.nbytes for name,v in arrays.items()},explicit_live_bytes=sum(v.nbytes for v in arrays.values())+w.bytes,ledger=ledger,scope='Dummy8GB allocation only plus compact uint32 metadata,8bitLUT/book and fixedtile streamingselector;64 tiledgraph iterations cross unconditional route-count bound. No actual8bit codes/index/ADC/quality; no concurrentquery or flushbuffer. Full corpus uninitialized. Compactmetadata gather not integrated.')
(O/'tiled_capacity8_dummy.json').write_text(json.dumps(obj,indent=2));print(json.dumps(obj),flush=True)
