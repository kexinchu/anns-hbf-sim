import socket,json,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,faiss
P=Path(__file__).resolve().parent;t=time.time();q=np.load(P/'queries.npy');v=q.copy().view('u4');q=((v+0x7fff+((v>>16)&1))&0xffff0000).view('f4');raw=np.memmap('/dev/shm/hbf_block10m.bf16',dtype='u2',mode='r',shape=(10000000,200));res=faiss.StandardGpuResources();best_s=np.full((len(q),10),-np.inf,'f4');best_i=np.full((len(q),10),-1,'i8')
for lo in range(0,10000000,1000000):
 x=(raw[lo:lo+1000000].astype('u4')<<16).view('f4');idx=faiss.GpuIndexFlatIP(res,200);idx.add(x);ss,ii=idx.search(q,10);ii+=lo;ss=np.concatenate([best_s,ss],1);ii=np.concatenate([best_i,ii],1);order=np.argsort(-ss,axis=1)[:,:10];best_s=np.take_along_axis(ss,order,1);best_i=np.take_along_axis(ii,order,1);del idx,x
np.savez(P/'gt_bf16.npz',ids=best_i,scores=best_s);gt=np.load(P/'gt.npz')['ids'];rc=[len(set(a)&set(b))/10 for a,b in zip(best_i[512:],gt[512:])];z=dict(bf16_exhaustive_recall_vs_fp32=float(np.mean(rc)),seconds=time.time()-t,queries=4096,scope='Offline BF16-rounded vectors and queries, FP32 exhaustive IP; not serving timing');(P/'bf16_reference.json').write_text(json.dumps(z));print(z)
