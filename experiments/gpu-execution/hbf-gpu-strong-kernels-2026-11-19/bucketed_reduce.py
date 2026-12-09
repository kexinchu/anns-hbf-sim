# Same IVF routes and raw FP32 scan, shape-bucketed pointer-batched SGEMM.
exec(open('list_gemm.py').read().split('rows=[];quality=[]')[0])
import ctypes as C
from blas import lib,handle,alpha,beta
from collections import defaultdict
lib.cublasSgemmBatched.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_int]
# Padding reads may cross into the next list; selectors mask these rows. Guard the last list.
dx=cp.concatenate((dx,cp.zeros((512,200),cp.float32)))
extra=r'''
extern "C" __global__ void packq(const float* q,const long long* ix,float* out,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n*200){long long r=ix[i/200];out[i]=r<0?0:q[r*200+i%200];}}
extern "C" __global__ void pick_sort(const float* S,const long long* xid,const long long* off,const long long* lens,const long long* dest,int m,int n,float* scores,long long* ids){
 int r=blockIdx.x,g=r/m,base=blockIdx.y*1024,t=threadIdx.x;long long d=dest[r];int len=lens[g];if(d<0||base>=len)return;
 typedef cub::BlockRadixSort<unsigned long long,256,4> Sort;__shared__ typename Sort::TempStorage temp;unsigned long long v[4];
 for(int j=0;j<4;j++){int i=base+t*4+j;v[j]=key(i<len?-S[(size_t)r*n+i]:1.0f/0.0f,i);}Sort(temp).Sort(v);
 for(int j=0;j<4;j++)if(t*4+j<10){int i=(unsigned)v[j];long long o=d+blockIdx.y*10+t*4+j;scores[o]=i<len?S[(size_t)r*n+i]:-1.0f/0.0f;ids[o]=i<len?xid[off[g]+i]:-1;}
}
#include <cub/block/block_reduce.cuh>
struct KeyMin { __device__ unsigned long long operator()(unsigned long long a,unsigned long long b) const{return a<b?a:b;} };
extern "C" __global__ void pick(const float* S,const long long* xid,const long long* off,const long long* lens,const long long* dest,int m,int n,float* scores,long long* ids){
 int r=blockIdx.x,g=r/m,base=blockIdx.y*1024,t=threadIdx.x;long long d=dest[r];int len=lens[g];if(d<0||base>=len)return;
 typedef cub::BlockReduce<unsigned long long,256> Reduce;__shared__ typename Reduce::TempStorage temp;__shared__ unsigned long long chosen;unsigned long long v[4];float sv[4];
 for(int j=0;j<4;j++){int i=base+t+j*256;sv[j]=i<len?S[(size_t)r*n+i]:-1.0f/0.0f;v[j]=key(-sv[j],i);}
 for(int k=0;k<10;k++){
  unsigned long long best=v[0];for(int j=1;j<4;j++)if(v[j]<best)best=v[j];unsigned long long win=Reduce(temp).Reduce(best,KeyMin());if(t==0)chosen=win;__syncthreads();
  for(int j=0;j<4;j++)if(v[j]==chosen){int i=(unsigned)v[j];scores[d+blockIdx.y*10+k]=sv[j];ids[d+blockIdx.y*10+k]=i<len?xid[off[g]+i]:-1;v[j]=~0ULL;}
  __syncthreads();
 }
}
'''
bmod=cp.RawModule(code=LIST_SRC+extra,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
pack=bmod.get_function('packq');pick=bmod.get_function('pick');rows=[]
for B in (128,1024):
 for lo in range(0,1024,B):
  t=time.perf_counter();tasks=[];dest=np.zeros((B,256),np.int64);qoff=[0]
  for r,ls0 in enumerate(routes[lo:lo+B]):
   for p,l in enumerate(ls0):
    dest[r,p]=len(tasks)*10
    for start in range(0,int(sizes[l]),1024):tasks.append((r,int(offsets[l])+start,min(1024,int(sizes[l])-start),len(tasks)*10))
   qoff.append(len(tasks)*10)
  buckets=defaultdict(list)
  for l in np.unique(routes[lo:lo+B]):
   rr,pp=np.where(routes[lo:lo+B]==l);m=1<<(len(rr)-1).bit_length();n=(int(sizes[l])+511)//512*512
   buckets[m,n].append((int(l),rr,dest[rr,pp]))
  planning_us=(time.perf_counter()-t)*1e6;t=time.perf_counter()
  dq=cp.asarray(q[lo:lo+B]);dtasks=cp.asarray(np.array(tasks,np.int64));dqo=cp.asarray(np.array(qoff,np.int64));ls=cp.empty(len(tasks)*10,cp.float32);li=cp.empty(len(tasks)*10,cp.int64);out=cp.empty((B,10),cp.int64)
  bb=[];executed=0;scorebytes=0
  for (m,n),groups in buckets.items():
   g=len(groups);qi=np.full((g,m),-1,np.int64);dd=qi.copy()
   for j,(l,rr,d) in enumerate(groups):qi[j,:len(rr)]=rr;dd[j,:len(rr)]=d
   qg=cp.empty((g*m,200),cp.float32);s=cp.empty((g*m,n),cp.float32)
   xp=cp.asarray(np.array([dx.data.ptr+int(offsets[l])*800 for l,_,_ in groups],np.uint64));qp=cp.asarray(np.array([qg.data.ptr+j*m*800 for j in range(g)],np.uint64));sp=cp.asarray(np.array([s.data.ptr+j*m*n*4 for j in range(g)],np.uint64))
   bb.append((m,n,g,cp.asarray(qi.ravel()),qg,s,xp,qp,sp,cp.asarray(dd.ravel()),cp.asarray(np.array([offsets[l] for l,_,_ in groups],np.int64)),cp.asarray(np.array([sizes[l] for l,_,_ in groups],np.int64))))
   executed+=g*m*n*400;scorebytes+=s.nbytes
  cp.cuda.runtime.deviceSynchronize();setup_us=(time.perf_counter()-t)*1e6
  def run_scan():scan((len(tasks),),(256,),(dx,did,dq,dtasks,ls,li));merge((B,),(256,),(ls,li,dqo,out))
  def run_bucket(mode='all'):
   set_stream()
   for m,n,g,qi,qg,s,xp,qp,sp,dd,off,lens in bb:
    if mode in ('all','pack'):pack(((g*m*200+255)//256,),(256,),(dq,qi,qg,g*m))
    if mode in ('all','gemm'):
     status=lib.cublasSgemmBatched(handle,1,0,n,m,200,C.byref(alpha),C.c_void_p(xp.data.ptr),200,C.c_void_p(qp.data.ptr),200,C.byref(beta),C.c_void_p(sp.data.ptr),n,g)
     if status:raise RuntimeError(status)
    if mode in ('all','select'):pick((g*m,(n+1023)//1024),(256,),(s,did,off,lens,dd,m,n,ls,li))
   if mode in ('all','merge'):merge((B,),(256,),(ls,li,dqo,out))
  run_scan();ref=cp.asnumpy(out);run_bucket();ans=cp.asnumpy(out)
  agree=float(np.mean([set(a)==set(b) for a,b in zip(ans,ref)]));assert agree==1.,agree
  rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+B])])
  wall=[]
  for rep in range(3):
   t=time.perf_counter_ns();run_bucket();cp.cuda.runtime.deviceSynchronize();wall.append((time.perf_counter_ns()-t)/1000)
  st=cp.cuda.Stream(non_blocking=True)
  with st:st.begin_capture();run_bucket();graph=st.end_capture()
  graph.launch(st);st.synchronize();tt=[]
  for rep in range(3):
   a,b=cp.cuda.Event(),cp.cuda.Event();a.record(st);graph.launch(st);b.record(st);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b)*1000)
  work=int(sum(sizes[l] for l in routes[lo:lo+B].ravel()))*400
  row=dict(batch=B,lo=lo,buckets=len(bb),planning_us=planning_us,metadata_setup_us=setup_us,ordinary_wall_us=float(np.mean(wall)),graph_device_us=float(np.mean(tt)),graph_round_us=tt,useful_flops=work,executed_flops=executed,padding_factor=executed/work,useful_TFLOPs=work/(np.mean(tt)*1e6),executed_TFLOPs=executed/(np.mean(tt)*1e6),recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9)),top10_set_agree=agree,score_bytes=scorebytes,gpu_used_bytes=cp.get_default_memory_pool().used_bytes())
  stages={}
  for mode in ('pack','gemm','select','merge'):
   with st:st.begin_capture();run_bucket(mode);sg=st.end_capture()
   sg.launch(st);st.synchronize();times=[]
   for rep in range(5):
    a,b=cp.cuda.Event(),cp.cuda.Event();a.record(st);sg.launch(st);b.record(st);b.synchronize();times.append(cp.cuda.get_elapsed_time(a,b)*1000)
   stages[mode]=dict(us=float(np.mean(times)),round_us=times)
  row['isolated_stages']=stages
  rows.append(row);print(row,flush=True);Path('bucketed_reduce.json').write_text(json.dumps(dict(rows=rows,scope='All 1024 queries per batch shape; top10 BlockReduce replaces full radix sort. Isolated warm stages diagnostic, not additive.'),indent=2))
  del bb,graph
