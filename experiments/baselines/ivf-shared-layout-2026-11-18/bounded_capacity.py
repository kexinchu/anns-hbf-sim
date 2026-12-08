import socket,json,gc,os
from pathlib import Path
import numpy as np,cupy as cp
from bounded_select import BoundedWorkspace
assert socket.gethostname()=='kexin-server'
O=Path(__file__).parent/'resident6';n=int(os.environ.get('CAPACITY_N','8486331'));k=60000;compact=os.environ.get('COMPACT_META','0')=='1';ledger=[]
def snap(label):
 free,total=cp.cuda.runtime.memGetInfo();ledger.append(dict(label=label,free_bytes=free,total_bytes=total,pool_used=cp.get_default_memory_pool().used_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes()))
w=BoundedWorkspace(n,k);x=cp.zeros(n,'f4');w(x);cp.cuda.Device().synchronize();stream=cp.cuda.Stream(non_blocking=True)
with stream:stream.begin_capture();w(x);graph=stream.end_capture()
graph.launch(stream);stream.synchronize();assert np.array_equal(cp.asnumpy(w.out),np.arange(k,dtype='i4'))
snap('compiled_graph_workspace_before_corpus');arrays={}
try:
 arrays['dummy_corpus']=cp.empty(8_000_000_000,'u1');snap('dummy_8GB_allocated')
 for name,shape,dtype in [('globalmeta',(1048576,2 if compact else 3),'u4' if compact else 'i8'),('coarse',(2,1024,64),'f4'),('book',(8,256,16),'f4'),('lut',(317,8,256),'f4'),('querymeta',(317,4),'i8'),('blockprefix',317,'i4'),('input',3056,'u1')]:arrays[name]=cp.empty(shape,dtype)
 snap('all_allocated');graph.launch(stream);stream.synchronize();assert np.array_equal(cp.asnumpy(w.out),np.arange(k,dtype='i4'));snap('graph_replayed_with_8GB_dummy')
 success=True;error=None
except cp.cuda.memory.OutOfMemoryError as e:success=False;error=str(e);snap('allocation_failed')
obj=dict(success=success,error=error,n=n,k=k,allocation_bytes={name:v.nbytes for name,v in arrays.items()},score_bytes=x.nbytes,selector_workspace_bytes=w.bytes,explicit_live_bytes=sum(v.nbytes for v in arrays.values())+x.nbytes+w.bytes,ledger=ledger,scope='Allocation-only dummy 8,000,000,000-byte corpus plus cell metadata as recorded in allocation_bytes, 8bit book/LUT, specified-N score buffer and captured bounded selector. NO actual8bit corpus/index/quality/ADC timing. One reused query workspace; no flush buffer; no concurrent query scratch.')
(O/f'bounded_capacity8_dummy_n{n}_compact{int(compact)}.json').write_text(json.dumps(obj,indent=2));print(json.dumps(obj),flush=True)
