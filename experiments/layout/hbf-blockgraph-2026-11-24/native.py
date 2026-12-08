import socket,time,json,os
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from cuvs.neighbors import cagra
from cuvs.common import Resources
P=Path(__file__).resolve().parent;stream=cp.cuda.get_current_stream();res=Resources(stream=stream.ptr);idx=cagra.load(str(P/os.environ.get('NATIVE_INDEX','native_mips26.idx')),resources=res);res.sync();q=np.load(P/'queries.npy');gt=np.load(P/'gt.npz')['ids'];bf=np.memmap('/dev/shm/hbf_block10m.bf16',dtype='u2',mode='r',shape=(10000000,200));inv=np.fromfile(P/'inverse.u32',dtype='u4')
k=cp.RawKernel(r'''#include <cuda_bf16.h>
extern "C" __global__ void rerank(const unsigned short*x,const unsigned short*q,float*s,int n,int R){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=n)return;float v=0;for(int d=l;d<200;d+=32)v=fmaf(__bfloat162float(((const __nv_bfloat16*)x)[(long long)w*200+d]),__bfloat162float(((const __nv_bfloat16*)q)[(long long)(w/R)*200+d]),v);for(int z=16;z;z/=2)v+=__shfl_down_sync(0xffffffff,v,z);if(l==0)s[w]=v;}''','rerank')
def ev(fn):
 a=cp.cuda.Event();b=cp.cuda.Event();a.record();out=fn();b.record();b.synchronize();return float(cp.cuda.get_elapsed_time(a,b)),out

def run(qq,itop=256,R=128,width=1):
 wall=time.perf_counter();xq=np.zeros((len(qq),208),'f4');xq[:,:200]=qq;dxq=cp.asarray(xq);params=cagra.SearchParams(itopk_size=itop,search_width=width)
 ms,ret=ev(lambda:cagra.search(params,idx,dxq,R,resources=res));ds,ids=ret;di=cp.asarray(ids);ii=di.get();t=time.perf_counter();xh=np.ascontiguousarray(bf[ii.ravel()]);dx=cp.asarray(xh);v=qq.copy().view('u4');dq=cp.asarray(((v+0x7fff+((v>>16)&1))>>16).astype('u2'));stream.synchronize();feed=(time.perf_counter()-t)*1000
 scores=cp.empty((len(qq),R),'f4');rm,_=ev(lambda:k(((scores.size+7)//8,),(256,),(dx,dq,scores,scores.size,R)));tm,order=ev(lambda:cp.argsort(-scores,axis=1)[:,:10]);ans=cp.take_along_axis(di,order,axis=1).get();elapsed=(time.perf_counter()-wall)*1000;free,total=cp.cuda.runtime.memGetInfo()
 pos=inv[ii.ravel()].astype('i8');off=(pos%64)*416;pages=np.unique(np.r_[(pos//64)*7+off//4096,(pos//64)*7+(off+399)//4096]).astype('u4')
 return ans,dict(B=len(qq),itop=itop,R=R,width=width,wall_ms=elapsed,feed_ms=feed,without_feed_ms=elapsed-feed,gpu_search_ms=ms,gpu_rerank_ms=rm,gpu_topk_ms=tm,gpu_compute_ms=ms+rm+tm,gpu_bytes=total-free,miss_pages=len(pages),pages=pages.tolist(),scope='Official VPQ CAGRA32, exact MIPS reduction, BF16 raw rerank; no persistent raw cache; same raw block layout without graph payload. Graph and compressed codes GPU-resident.')
if __name__=='__main__':
 run(q[:8]);rows=[]
 for itop,R,w in [(128,64,1),(256,128,1),(512,256,1),(512,256,2),(1024,256,2)]:
  rr=[]
  for lo in range(0,128,64):
   a,z=run(q[lo:lo+64],itop,R,w);z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt[lo:lo+64])]))
   rr.append(z)
  row=dict(itop=itop,R=R,width=w,recall=float(np.mean([x['recall'] for x in rr])),gpu_bytes=max(x['gpu_bytes'] for x in rr),records=rr);rows.append(row);(P/'native_tune128.json').write_text(json.dumps(rows));print({k:v for k,v in row.items() if k!='records'},flush=True)
 print('NATIVE TUNE COMPLETE',flush=True)
