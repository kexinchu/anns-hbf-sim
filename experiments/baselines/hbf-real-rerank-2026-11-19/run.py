import os,time,json,hashlib,sys,struct
from pathlib import Path
import numpy as np,cupy as cp,faiss
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');O=Path.cwd()
qz=np.load(R/'refine_inputs/test_queries.npz');q=qz['queries'];gt=np.load(R/'refine_inputs/test_gt.npz')['ids'][:,:10]
ids=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids'];N,K=ids.shape;D=q.shape[1]
assert (N,K,D)==(1024,1024,200) and ids.min()>=0
base=Path('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin')
nb,dim=struct.unpack('<II',open(base,'rb').read(8));assert dim==D
x=None if os.getenv('REUSE_PAYLOAD') else np.array(np.memmap(base,dtype='<f4',offset=8,mode='r',shape=(nb,D)),copy=True)
print('database loaded',flush=True)
src=r'''
#include <cuda_bf16.h>
#include <cuda_fp8.h>
extern "C" __global__ void encode(const float* x, __nv_bfloat16* b, __nv_fp8_e4m3* f,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){b[i]=__float2bfloat16(x[i]);f[i]=__nv_fp8_e4m3(x[i]);}}
extern "C" __global__ void table(float* a){__nv_fp8_e4m3 f;f.__x=threadIdx.x;a[threadIdx.x]=float(f);}
'''
for name,typ,load in [('fp32','float','x[j]'),('bf16','__nv_bfloat16','__bfloat162float(x[j])'),('fp8','unsigned char','lut[x[j]]')]:
 src+=f'''
extern "C" __global__ void dot_{name}(const {typ}* X,const float* q,float* out,int K,int D,const float* tab){{
 __shared__ float qs[200],lut[256];int t=threadIdx.x;
 if(t<D)qs[t]=q[blockIdx.y*D+t];if(t<256)lut[t]=tab[t];__syncthreads();
 int i=blockIdx.x*blockDim.x+t;if(i>=K)return;
 const {typ}* x=X+((size_t)blockIdx.y*K+i)*D;float v=0;
 for(int j=0;j<D;j++)v=fmaf({load},qs[j],v);
 out[(size_t)blockIdx.y*K+i]=-v;
}}
'''
mod=cp.RawModule(code=src,options=('--std=c++17',));tab=cp.empty(256,cp.float32);mod.get_function('table')((1,),(256,),(tab,))
# Offline gathered payloads; no online quantization hidden inside measured service.
payload={n:np.lib.format.open_memmap(O/(n+'.npy'),mode='r+' if os.getenv('REUSE_PAYLOAD') else 'w+',dtype=dt,shape=(N,K,D)) for n,dt in [('fp32',np.float32),('bf16',np.uint16),('fp8',np.uint8)]}
for lo in ([] if os.getenv('REUSE_PAYLOAD') else range(0,N,32)):
 a=np.ascontiguousarray(x[ids[lo:lo+32]]);payload['fp32'][lo:lo+32]=a
 da=cp.asarray(a);db=cp.empty(a.shape,cp.uint16);df=cp.empty(a.shape,cp.uint8)
 mod.get_function('encode')(((a.size+255)//256,),(256,),(da,db,df,a.size))
 payload['bf16'][lo:lo+32]=cp.asnumpy(db);payload['fp8'][lo:lo+32]=cp.asnumpy(df)
for a in payload.values():a.flush()
faiss.omp_set_num_threads(8);res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2)
idx=faiss.index_cpu_to_gpu(res,0,faiss.read_index(str(R/'refine_inputs/ivf4096_pq40.faiss')));idx.nprobe=256
rows=[];answers={};quality=[]
for B in (1,32,128):
 dq=cp.empty((B,D),cp.float32);ds=cp.empty((B,K),cp.float32)
 dev={n:cp.empty((B,K,D),a.dtype) for n,a in payload.items()}
 pins={n:cp.cuda.alloc_pinned_memory(B*K*D*a.dtype.itemsize) for n,a in payload.items()}
 host={n:np.frombuffer(pins[n],dtype=a.dtype,count=B*K*D).reshape(B,K,D) for n,a in payload.items()}
 # Compile kernels before measurement.
 for n in payload:mod.get_function('dot_'+n)(((K+255)//256,B),(256,),(dev[n],dq,ds,K,D,tab))
 cp.cuda.runtime.deviceSynchronize()
 for rep in range(4):
  names=list(payload);names=names[rep%3:]+names[:rep%3]
  for name in names:
   outputs=[]
   for lo in range(0,N,B):
    qq=np.ascontiguousarray(q[lo:lo+B]);events=[cp.cuda.Event() for _ in range(4)]
    start=time.perf_counter_ns();_,got=idx.search(qq,K);produced=time.perf_counter_ns()
    # Verify the common candidate set after the continuous timed request.
    t=time.perf_counter_ns();np.copyto(host[name],payload[name][lo:lo+B]);staged=time.perf_counter_ns()
    events[0].record();dev[name].set(host[name]);dq.set(qq);events[1].record()
    mod.get_function('dot_'+name)(((K+255)//256,B),(256,),(dev[name],dq,ds,K,D,tab));events[2].record()
    p=cp.argpartition(ds,9,axis=1)[:,:10];v=cp.take_along_axis(ds,p,axis=1);p=cp.take_along_axis(p,cp.argsort(v,axis=1),axis=1)
    events[3].record();pos=cp.asnumpy(p);result=np.take_along_axis(ids[lo:lo+B],pos,axis=1);end=time.perf_counter_ns()
    assert np.array_equal(np.sort(got,axis=1),np.sort(ids[lo:lo+B],axis=1)),'candidate set mismatch'
    outputs.append(result)
    if rep:
     phases=[cp.cuda.get_elapsed_time(events[i],events[i+1])*1000 for i in range(3)]
     rows.append(dict(batch=B,repeat=rep,format=name,lo=lo,producer_us=(produced-start)/1000,stage_us=(staged-t)/1000,h2d_us=phases[0],dot_us=phases[1],select_us=phases[2],rerank_wall_us=(end-t)/1000,e2e_host_payload_us=(end-start)/1000))
   if rep==3:
    ans=np.concatenate(outputs);answers[f'{B}_{name}']=ans
    recall=np.array([len(set(v)&set(g))/10 for v,g in zip(ans,gt)])
    quality.append(dict(batch=B,format=name,recall=float(recall.mean()),good_fraction=float((recall>=.9).mean()),qualified=bool(recall.mean()>=.95 and (recall>=.9).mean()>=.9)))
 print('finished batch',B,flush=True)
summary=[]
for B in (1,32,128):
 for n in payload:
  rr=[r for r in rows if r['batch']==B and r['format']==n]
  summary.append(dict(batch=B,format=n,**{k:float(np.mean([r[k] for r in rr])) for k in ['producer_us','stage_us','h2d_us','dot_us','select_us','rerank_wall_us','e2e_host_payload_us']}))
np.savez('answers.npz',**answers)
manifest={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),'query_sha256':hashlib.sha256(q.tobytes()).hexdigest(),'gt_sha256':hashlib.sha256(gt.tobytes()).hexdigest(),'quality':quality,'summary':summary,'rows':rows,'scope':'Actual IVF-PQ producer + prestaged host payload copy + H2D + dot + top10 + D2H/ID mapping. Excludes storage reads, offline encoding/gather, startup. Common full input candidates, unscaled E4M3, FP32 query/accumulation. Not physical HBF E2E.'}
Path('result.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'quality':quality,'summary':summary},indent=2))
