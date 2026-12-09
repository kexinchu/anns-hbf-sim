import hashlib,json,socket
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import cupy as cp
from grouped_blas import GroupedBlas
root=Path(__file__).parent
worker=cp.cuda.Stream(non_blocking=True)
other=cp.cuda.Stream(non_blocking=True)
blas=GroupedBlas(worker)
A=cp.asarray(np.arange(7*128,dtype=np.float32).reshape(7,128)%13)
B=cp.asarray(np.asfortranarray(np.arange(128*3,dtype=np.float32).reshape(128,3)%11))
C=cp.empty((7,3),dtype=np.float32,order='F')
cp.cuda.get_current_stream().synchronize()
ref=cp.asnumpy(A).astype(np.float64)@cp.asnumpy(B).astype(np.float64)
checks=[]
for name,caller in [('null',cp.cuda.Stream.null),('worker_use',worker),('other_use',other)]:
    caller.use();before=cp.cuda.get_current_stream().ptr
    plan=blas.prepare([(A,B,C)])
    after=cp.cuda.get_current_stream().ptr
    assert before==after,(name,before,after)
    for mode in ['grouped','bucketed']:
        blas.execute(plan,mode);worker.synchronize()
        assert np.array_equal(cp.asnumpy(C,stream=worker),ref)
    checks.append(dict(case=name,before=before,after=after,correct=True))
with other:
    before=cp.cuda.get_current_stream().ptr
    plan=blas.prepare([(A,B,C)])
    after=cp.cuda.get_current_stream().ptr
    assert before==after
    checks.append(dict(case='nested_other_context',before=before,after=after,correct=True))
blas.close()
r=dict(status='pass',checks=checks,wrapper_sha256=hashlib.sha256((root/'grouped_blas.py').read_bytes()).hexdigest(),scope='Short correctness only: caller stream preserved and two GEMM modes exact on small integer FP32 matrices; no performance claim.')
(root/'GROUPED_STREAM_FIX_TEST.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
