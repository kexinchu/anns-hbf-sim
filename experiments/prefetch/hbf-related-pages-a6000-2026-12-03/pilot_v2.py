import os,time,json,hashlib,subprocess,statistics,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
N=10_000_000;D=200;S=3;PAGE=4096
OLD=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
QROOT=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while b:=f.read(16<<20):h.update(b)
 return h.hexdigest()
def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 with (P/'guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),foreign=foreign))+'\n')
 if foreign:raise RuntimeError('Foreign GPU1 process: '+str(foreign))
guard()
assert sha(OLD/'graph.u32')==json.loads((OLD/'build_complete.json').read_text())['graph_sha256']
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,D))[:N]
graph=np.memmap(OLD/'graph.u32',dtype='u4',mode='r',shape=(N,64))
order=np.memmap(OLD/'order.u32',dtype='u4',mode='r',shape=(N,))
inv=np.memmap(OLD/'inverse.u32',dtype='u4',mode='r',shape=(N,))
assert np.array_equal(inv[order],np.arange(N,dtype='u4'))
manifest=dict(N=N,D=D,page_bytes=PAGE,records_per_page=S,record_bytes=1056,metric='inner_product',layout='archived graph-BFS permutation regrouped into 3 records/page; not full Starling',graph_sha256=sha(OLD/'graph.u32'),order_sha256=sha(OLD/'order.u32'),gpu='A6000 GPU1',hardware_calibrated=False,source_sha256=sha(__file__))
(P/'manifest.json').write_text(json.dumps(manifest,indent=2))
import cupy as cp
cp.cuda.Device(0).use()
CODE=r'''
extern "C" __global__ void score(const unsigned char* data,const float* q,float* out,int n){
 int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(warp>=n)return;
 const float* x=(const float*)(data+(warp/3)*4096+(warp%3)*1056);
 float sum=0;for(int j=lane;j<200;j+=32)sum+=x[j]*q[j];
 for(int off=16;off;off/=2)sum+=__shfl_down_sync(0xffffffff,sum,off);
 if(lane==0)out[warp]=sum;
}
extern "C" __global__ void top(const float* a,const int* ids,float* o,int* oi,int n){
 int t=threadIdx.x; int begin=blockIdx.x*256; int end=min(n,begin+256);int picked[10];
 for(int k=0;k<10;k++){
 float best=__int_as_float(0xff800000);int id=2147483647;
 for(int j=begin+t;j<end;j+=32){int v=ids?ids[j]:j;bool used=false;for(int z=0;z<k;z++)used|=picked[z]==v;
 if(!used&&(a[j]>best||(a[j]==best&&v<id))){best=a[j];id=v;}}
 for(int off=16;off;off/=2){float sb=__shfl_down_sync(0xffffffff,best,off);int si=__shfl_down_sync(0xffffffff,id,off);if(sb>best||(sb==best&&si<id)){best=sb;id=si;}}
 picked[k]=__shfl_sync(0xffffffff,id,0);
 if(t==0){o[blockIdx.x*10+k]=best;oi[blockIdx.x*10+k]=id;}
 }

}
'''
mod=cp.RawModule(code=CODE,options=('--std=c++17','--fmad=false'))
score=mod.get_function('score');top=mod.get_function('top')
q=np.load(QROOT/'validation.npy')[0];dq=cp.asarray(q)
bench=[];rng=np.random.default_rng(20261203)
for pages in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:
 guard(); ids=rng.integers(0,N,size=pages*S);x=np.asarray(base[ids]);g=np.asarray(graph[ids]);
 host=np.zeros((pages,PAGE),dtype='u1')
 for j in range(S):
  host[:,j*1056:j*1056+800]=x[j::S].copy().view('u1').reshape(pages,800)
  host[:,j*1056+800:(j+1)*1056]=g[j::S].copy().view('u1').reshape(pages,256)
 data=cp.asarray(host);out=cp.empty(pages*S,'f4');blocks=(pages*S+255)//256
 # reduction tree preserves exact top10 within each block, then across blocks
 arrays=[];nn=pages*S
 while True:
  nb=(nn+255)//256;arrays.append((cp.empty(nb*10,'f4'),cp.empty(nb*10,'i4'),nn,nb));
  if nb==1:break
  nn=nb*10
 def work(threads=128):
  score(((pages*S*32+threads-1)//threads,),(threads,),(data,dq,out,np.int32(pages*S)))
  a=out;ii=np.uint64(0)
  for ov,oi,nn,nb in arrays:
   top((nb,),(32,),(a,ii,ov,oi,np.int32(nn)));a=ov;ii=oi
 for _ in range(5):work()
 cp.cuda.Stream.null.synchronize()
 ref=x.astype('f8')@q.astype('f8');actual=out.get();assert np.allclose(actual,ref,atol=3e-6,rtol=2e-5)
 got=arrays[-1][1].get()[:min(10,len(ids))];expected=np.lexsort((np.arange(len(ids)),-ref))[:len(got)]
 assert np.array_equal(got,expected),(pages,got,expected)
 variants=[]
 for threads in [128,256]:
  stream=cp.cuda.Stream(non_blocking=True)
  with stream:
   stream.begin_capture()
   for _ in range(20):work(threads)
   capture=stream.end_capture()
  times=[]
  for rep in range(7):
   st,en=cp.cuda.Event(),cp.cuda.Event();st.record(stream);capture.launch(stream);en.record(stream);en.synchronize();times.append(cp.cuda.get_elapsed_time(st,en)*1000/20)
  variants.append(dict(threads=threads,warm_us_median=float(np.median(times)),warm_us_samples=times))
 best=min(variants,key=lambda z:z['warm_us_median'])
 # Streaming-like cold probe: evict L2 outside timed region; score and selection timed together.
 evict=cp.empty(64*1024**2,'u1');cold=[]
 for rep in range(15):
  evict.fill(rep);st,en=cp.cuda.Event(),cp.cuda.Event();st.record();work(best['threads']);en.record();en.synchronize();cold.append(cp.cuda.get_elapsed_time(st,en)*1000)
 row=dict(pages=pages,n_vectors=pages*S,bytes=pages*PAGE,variants=variants,best_threads=best['threads'],warm_us=best['warm_us_median'],cold_us=float(np.median(cold)),cold_samples=cold,max_abs_score_error=float(np.max(np.abs(actual-ref))),top10_correct=True)
 bench.append(row);(P/'compute.json').write_text(json.dumps(bench,indent=2));print('BENCH',pages,row['warm_us'],row['cold_us'],flush=True)
 del data,out,arrays,evict,capture;cp.get_default_memory_pool().free_all_blocks()
guard()
if os.environ.get('COMPUTE_ONLY')=='1':
 print('COMPUTE_DONE',flush=True);raise SystemExit(0)
# CPU reference closed loop. No GPU hardware prediction of control cost.
def members(p):return np.asarray(order[p*S:min(N,(p+1)*S)],dtype='i8')
relcache={}
def related(p):
 if p not in relcache:
  edges=np.asarray(graph[members(p)]).ravel();pg=np.asarray(inv[edges],dtype='i8')//S
  unique,cnt=np.unique(pg,return_counts=True);mask=unique!=p;unique,cnt=unique[mask],cnt[mask]
  ix=np.lexsort((unique,-cnt));relcache[p]=unique[ix][:32].tolist()
 return relcache[p]
def search(q,extra,mode,L=128):
 cand={};expanded=set();seenpages=set();rounds=[];added=0
 def consume(pg):
  nonlocal added
  vv=np.concatenate([members(p) for p in pg]);ss=np.asarray(base[vv])@q
  for v,s in zip(vv,ss):cand[int(v)]=float(s)
  added+=len(vv)
 def trim():
  nonlocal cand
  cand=dict(sorted(cand.items(),key=lambda z:(-z[1],z[0]))[:L])
 initial=sorted(set(int(inv[x])//S for x in [0,N//4,N//2,3*N//4]));consume(initial);seenpages.update(initial);rounds.append(initial);trim()
 while len(rounds)<512:
  todo=[v for v in cand if v not in expanded]
  if not todo:break
  v=max(todo,key=lambda z:(cand[z],-z));expanded.add(v)
  demand=sorted(set(int(x)//S for x in inv[graph[v]])-seenpages)
  pg=list(demand)
  if extra and demand:
   if mode=='edge':
    # offline graph-only page directory, no query/future trace in ranking
    votes=collections.Counter()
    for p in demand:
     for rank,r in enumerate(related(p)):votes[r]+=1/(rank+1)
    candidates=sorted(votes,key=lambda r:(-votes[r],r))
   else:
    candidates=rng.integers(0,(N+S-1)//S,size=extra*2).tolist()
   pg+= [p for p in candidates if p not in seenpages and p not in pg][:extra]
  if pg:
   consume(pg);seenpages.update(pg);rounds.append(pg);trim()
 ids=sorted(cand,key=lambda v:(-cand[v],v))[:10]
 return dict(ids=ids,round_pages=[len(x) for x in rounds],pages=len(seenpages),rounds=len(rounds),scored=added,expanded=len(expanded),capped=len(rounds)>=512)
queries=np.load(QROOT/'test.npy')[:32];gt=np.load(QROOT/'gt.npz')['ids'][512:544]
rows=[]
for mode,extra in [('edge',0),('edge',4),('edge',16),('edge',64),('random',16)]:
 for qi,q in enumerate(queries):
  r=search(q,extra,mode);r.update(mode=mode,extra=extra,query=qi,recall=len(set(r['ids'])&set(map(int,gt[qi])))/10);rows.append(r)
 (P/'search.json').write_text(json.dumps(rows));print('SEARCH',mode,extra,'recall',np.mean([x['recall'] for x in rows if x['mode']==mode and x['extra']==extra]),flush=True)
# Parametric cold read model: finite banks, finite queue and link; latency swept, not calibrated.
def read_us(pages,lat,bw,banks,qd):
 import heapq
 bank=[0.]*banks;heap=[0.]*qd;link=0.
 for p in range(pages):
  admit=heapq.heappop(heap);b=p%banks;ready=max(admit,bank[b])+lat;bank[b]=ready
  link=max(link,ready)+PAGE/(bw*1e3);heapq.heappush(heap,link)
 return link
assert abs(read_us(1,20,3000,512,256)-(20+4096/3e6))<1e-9
assert read_us(513,20,3000,512,512)>=40
bp=np.array([r['pages'] for r in bench]);bt=np.array([r['warm_us'] for r in bench])
models=[]
for lat in [3,10,20,50]:
 for bw in [100,1000,3000]:
  for qd in [32,256]:
   for row in rows:
    gpu=sum(float(np.interp(p,bp,bt)) for p in row['round_pages'])
    io=sum(read_us(p,lat,bw,512,qd) for p in row['round_pages'])
    models.append(dict(query=row['query'],mode=row['mode'],extra=row['extra'],recall=row['recall'],lat_us=lat,bw_GBs=bw,qd=qd,gpu_us=gpu,read_us=io,conditional_us=gpu+io))
(P/'model.json').write_text(json.dumps(models))
(P/'done.json').write_text(json.dumps(dict(complete=True,new_gpu_measurement=True,new_hbf_measurement=False,model='512 banks round-robin cold pages, fixed service latency, QD limit, serialized link; serial rounds and GPU; directory/control cost excluded',query_count=32,notes='Exploratory fixed L128, not matched recall or tuned strong baseline. CUDA graph warm timings optimistic; cold timings include Python issuance gaps. CPU BLAS reference FP32; page packing full FP32 + uint32 adjacency.'),indent=2))
print('DONE',flush=True)
