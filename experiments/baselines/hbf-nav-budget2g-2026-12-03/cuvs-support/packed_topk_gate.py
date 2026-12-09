"""Call run_gate() only in a parent-authorized remote GPU window. No implicit run."""
def run_gate():
 import socket
 assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02')
 import numpy as np,cupy as cp
 rng=np.random.default_rng(417)
 # Deliberately quantized ties and both signs of zero; unique IDs within each row.
 ids=np.stack([rng.choice(32000000,size=1024,replace=False) for _ in range(8)]).astype(np.int64)
 scores=rng.integers(0,50,size=(8,1024)).astype(np.float32);scores[:,0]=np.float32(-0.0)
 ds=cp.asarray(scores);di=cp.asarray(ids)
 bits=cp.where(ds==0,cp.uint32(0),ds.view(cp.uint32))
 keys=(bits.astype(cp.uint64)<<cp.uint64(32))|di.astype(cp.uint64)
 got=cp.take_along_axis(di,cp.argsort(keys,axis=1),axis=1).get()
 expected=np.take_along_axis(ids,np.lexsort((ids,scores),axis=1),axis=1)
 assert np.array_equal(got,expected),'GPU packed order != CPU distance/ID lexsort'
 # Test direct pinned gather without a full pageable candidate allocation.
 raw=rng.normal(size=(4096,512)).astype(np.float32);candidate=rng.integers(0,len(raw),size=(8,256),dtype=np.int64)
 mem=cp.cuda.alloc_pinned_memory(8*256*512*4);out=np.frombuffer(mem,dtype=np.float32).reshape(8,256,512)
 assert ((candidate>=0)&(candidate<len(raw))).all()
 np.take(raw,candidate.ravel(),axis=0,out=out.reshape(-1,512),mode='clip')
 assert np.array_equal(out,raw[candidate])
 return {'complete':True,'rows':8,'R':1024,'full_order_equal':True,'pinned_take_equal':True,'scope':'support correctness only'}
