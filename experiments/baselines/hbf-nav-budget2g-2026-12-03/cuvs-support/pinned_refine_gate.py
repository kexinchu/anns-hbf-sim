"""Real-vector B128/R1024 multi-chunk DMA correctness gate; explicitly invoked only.
This IVF control has no cache. Graph page/vector hit/miss fixtures live in serve_quality.
"""
def run_gate(base, queries, source):
 import ast, hashlib, socket, struct
 import numpy as np
 import cupy as cp
 assert socket.gethostname().split('.')[0]=='cloudsys01'
 text=open(source).read(); tree=ast.parse(text)
 kernels=[n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call)
          and isinstance(n.func,ast.Attribute) and n.func.attr=='RawKernel']
 assert len(kernels)==1
 def fbin(path):
  with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
  assert d==512
  return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
 raw=fbin(base);qh=np.array(fbin(queries)[:128],copy=True)
 B,C,R=128,256,1024
 # Real source vectors, unique per row, spread over the full corpus.
 ids=(np.arange(B*R,dtype=np.int64).reshape(B,R)*239+17)%len(raw)
 assert all(len(np.unique(row))==R for row in ids)
 pin=cp.cuda.alloc_pinned_memory(B*C*512*4)
 hv=np.frombuffer(pin,dtype='f4').reshape(B,C,512)
 q=cp.asarray(qh);x=cp.empty((B,C,512),'f4');scores=cp.empty((B,R),'f4')
 kernel=cp.RawKernel(kernels[0],'score');done=cp.cuda.Event();pending=False
 expected=np.empty((B,R),'f4')
 for lo in range(0,R,C):
  if pending:done.synchronize()
  np.take(raw,ids[:,lo:lo+C].ravel(),axis=0,out=hv.reshape(-1,512),mode='clip')
  # CPU reference is computed before DMA; host source remains alive throughout.
  diff=hv-qh[:,None,:];expected[:,lo:lo+C]=np.sum(diff*diff,axis=2,dtype='f4')
  x.set(hv);done.record();pending=True
  kernel(((B*C+7)//8,),(256,),(x,q,scores,B,C,R,lo))
 got=scores.get();assert np.isfinite(got).all()
 assert np.allclose(got,expected,rtol=3e-6,atol=1e-5),'multichunk source reuse mismatch'
 dids=cp.asarray(ids);bits=cp.where(scores==0,cp.uint32(0),scores.view(cp.uint32))
 keys=(bits.astype(cp.uint64)<<cp.uint64(32))|dids.astype(cp.uint64)
 actual=cp.take_along_axis(dids,cp.argsort(keys,axis=1),axis=1).get()
 reference=np.take_along_axis(ids,np.lexsort((ids,got),axis=1),axis=1)
 assert np.array_equal(actual,reference)
 return dict(complete=True,B=B,R=R,chunks=R//C,source_sha256=hashlib.sha256(text.encode()).hexdigest(),
             full_order_equal=True,max_score_error=float(np.max(np.abs(got-expected))),
             scope='DMA/source and same-kernel exact refinement correctness; no latency or ANN quality claim')
