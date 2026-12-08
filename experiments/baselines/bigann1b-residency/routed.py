"""Optimistic screen for specific routed residual-PQ searches on official 1B GT."""
from pathlib import Path
import faiss as f, numpy as np, json, traceback, os
r=Path('/data/bigann1b-gate')
def main():
 f.omp_set_num_threads(6)
 def mm(file,dtype,shape):
  return np.memmap(r/file,dtype,'r',offset=8,shape=shape)
 x=mm('base.bin','u1',(10**9,128)); q=mm('query.bin','u1',(10000,128)); g=mm('gt.bin','<u4',(10000,100))
 rng=np.random.default_rng(474); train=x[np.sort(rng.integers(len(x),size=655360))].astype('f4')
 for k in [4096,16384]:
  for m in [4,8]:
   out=r/f'routed-{k}-{m}.json'
   if out.exists(): continue
   idx=f.IndexIVFPQ(f.IndexFlatL2(128),128,k,m,8); idx.cp.niter=15;idx.train(train)
   probes=np.array([1,4,16,64,256,1024,k]); h=np.zeros(len(probes),'i8'); rows=[]
   for lo in range(0,len(q),16):
    z=q[lo:lo+16].astype('f4'); v=x[g[lo:lo+16]].reshape(-1,128).astype('f4')
    code=idx.sa_encode(v); rec=idx.sa_decode(code).reshape(-1,100,128)
    lists=code[:,0].astype('i4')+256*code[:,1].astype('i4')
    _,order=idx.quantizer.search(z,k); ranks=np.argsort(order,axis=1)
    rank=np.take_along_axis(ranks,lists.reshape(-1,100),axis=1)
    dist=((rec-z[:,None])**2).sum(2); local=[]
    for i,p in enumerate(probes):
     ok=rank<p; sel=np.argsort(np.where(ok,dist,np.inf),kind='stable',axis=1)[:,:10]
     hits=((sel<10)&np.take_along_axis(ok,sel,axis=1)).sum(1)
     h[i]+=hits.sum(); local.append(hits.tolist())
    rows.append(local); tested=lo+len(z); upper=(h+10*(len(q)-tested))/(10*len(q))
    if upper.max()<.95:break
   tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(nlist=k,pq_bytes=m,nprobe=probes.tolist(),tested=tested,upper=upper.tolist(),hits_by_batch=rows,meaning='GT100 routed subset only; unseen queries optimistic; no GPU residency claim')));os.replace(tmp,out)
if __name__=='__main__':
 try:main()
 except BaseException:(r/'routed.error').write_text(traceback.format_exc());raise
