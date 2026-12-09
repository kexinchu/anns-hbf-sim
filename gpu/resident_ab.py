"""Frozen SIFT1M graph: native CAGRA A vs host-controlled resident traversal B.
Uninstrumented end-to-end timing and separately captured GPU interval diagnostics.
"""
import argparse,pathlib,json,hashlib,os,subprocess,time,math
import numpy as np
import cupy as cp
import cuvs
from cuvs.neighbors import cagra
from cuvs_stream import resources_for
from cuda_clock import record_external
ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--graph',required=True);ap.add_argument('--out',required=True);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--smoke',action='store_true');ap.add_argument('--profile',action='store_true');ap.add_argument('--corrupt',action='store_true');a=ap.parse_args()
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
uuid=os.environ.get('CUDA_VISIBLE_DEVICES','');assert uuid.startswith('GPU-')
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
for line in processes.splitlines():
 f=[x.strip() for x in line.split(',')]
 if f[0]==uuid:assert int(f[1])==os.getpid(),'GPU busy'
(out/'gpu-before.txt').write_text(processes)
def vecs(path,dtype):
 r=np.memmap(path,dtype='int32',mode='r');d=int(r[0]);r=r.reshape(-1,d+1);assert np.all(r[:,0]==d);return np.ascontiguousarray(r[:,1:].view(dtype))
root=pathlib.Path(a.dataset);x=vecs(root/'sift_base.fvecs','float32');q=vecs(root/'sift_query.fvecs','float32');gt=vecs(root/'sift_groundtruth.ivecs','int32')[:,:10]
g=np.load(a.graph);gh=hashlib.sha256(g.tobytes()).hexdigest();assert gh=='5d002351ca0a847036319cafa4c150a827f79e16c1b957528b71d9fbba906fd1'
qids=np.arange(64)*10000//64
if a.smoke:qids=qids[:2]
protocol={'schema':'resident-ab-v1','graph_sha256':gh,'qids':qids.tolist(),'custom_beams':[16,32,64,128,256],'native_itopk':[32,64,128,256,512],'width':4,'max_rounds':64,'batch':1,'repeats':a.repeats,'warmup_queries':3,'arrival':'sequential closed loop','gpu_uuid':uuid,'cuvs':cuvs.__version__,'cupy':cp.__version__,'numpy':np.__version__,'e2e_boundary':'resident query input to CPU top10 IDs available; includes host control, metadata transfer and output download; excludes setup/warmup/instrumentation','gpu_boundary':'external event nodes and kernels captured together; diagnostic pass separate from e2e; includes device event overhead','calibration_indices':list(range(16)),'validation_indices':list(range(16,64)),'c_gate':{'median_relative_error_max':0.10,'p95_relative_error_max':0.20},'hardware_calibrated':False}
if a.profile:
 protocol['custom_beams']=[128];protocol['native_itopk']=[128];protocol['diagnostic']='Nsight-only run, not primary timing samples'
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
dx=cp.asarray(x);dg=cp.asarray(g);dq=cp.asarray(q[qids]);stream=cp.cuda.Stream(non_blocking=True);handle=resources_for(stream)
cp.cuda.runtime.deviceSynchronize()
idx=cagra.from_graph(dg,dx,metric='sqeuclidean',resources=handle);handle.sync()
assert hashlib.sha256(cp.asarray(idx.graph).get().tobytes()).hexdigest()==gh
protocol['graph_import']='official from_graph; public C ABI stream set/get workaround; graph hash verified before/after search'
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
print('frozen_graph_loaded',flush=True)
kernel=cp.RawKernel(r'''extern "C" __global__ void resident(const float*x,const unsigned int*g,const unsigned int*ids,int n,const float*q,float*s,unsigned int*nb,int adj){int t=blockDim.x*blockIdx.x+threadIdx.x;if(adj){if(t<n*32)nb[t]=g[(unsigned long long)ids[t/32]*32+t%32];}else{if(t>=n)return;const float*v=x+(unsigned long long)ids[t]*128;float sum=0;for(int j=0;j<128;j++){float d=v[j]-q[j];sum+=d*d;}s[t]=sum;}}''','resident')
# Reusable bounded buffers; each iteration has at most 4*32 new vertices.
dids=cp.empty(128,dtype='uint32');scores=cp.empty(128,dtype='float32');neighbors=cp.empty((128,32),dtype='uint32')
with stream:kernel((1,),(128,),(dx,dg,dids,np.int32(0),dq[0],scores,neighbors,np.int32(0)))
stream.synchronize()
def consume(ids,qi,adj,diagnostic=False):
 n=len(ids);assert 0<n<=128
 stage=time.perf_counter() if diagnostic else 0;dids[:n].set(np.asarray(ids,dtype='uint32'),stream=stream);stream.synchronize();upload=time.perf_counter()-stage if diagnostic else None
 count=n*32 if adj else n
 args=(dx,dg,dids,np.int32(n),dq[qi],scores,neighbors,np.int32(adj))
 if diagnostic:
  b=cp.cuda.Event();e=cp.cuda.Event()
  with stream:
   stream.begin_capture();record_external(b,stream);kernel(((count+127)//128,),(128,),args);record_external(e,stream);captured=stream.end_capture();captured.launch(stream)
  e.synchronize();gpu=cp.cuda.get_elapsed_time(b,e)*1e6
 else:
  with stream:kernel(((count+127)//128,),(128,),args)
  stream.synchronize();gpu=None
 stage=time.perf_counter() if diagnostic else 0;values=(neighbors[:n] if adj else scores[:n]).get(stream=stream);stream.synchronize();download=time.perf_counter()-stage if diagnostic else None
 if not diagnostic:return values,None
 return values,{'adj':adj,'n':n,'gpu_ns':gpu,'upload_s':upload,'download_s':download,'ids':list(map(int,ids))}
def walk(qi,beam,mode):
 pool={};visited=set();expanded=set();trace=[];ops=[]
 def get(ids,adj=False):
  if mode=='cpu':
   if adj:return g[ids]
   z=x[ids].astype('int64')-q[qids[qi]].astype('int64');return (z*z).sum(1)
  values,op=consume(ids,qi,adj,mode=='diag')
  if op is not None:ops.append(op)
  return values
 seeds=[0,len(x)//4,len(x)//2,3*len(x)//4];pool.update(zip(seeds,get(seeds)));visited.update(seeds)
 for step in range(64):
  frontier=[i for i in sorted(pool,key=lambda z:(pool[z],z)) if i not in expanded][:4]
  if not frontier:break
  adj=get(frontier,True);new=sorted({int(j) for row in adj for j in row}-visited);expanded.update(frontier);visited.update(new)
  if new:pool.update(zip(new,get(new)))
  keep=sorted(pool,key=lambda z:(pool[z],z))[:beam];pool={i:pool[i] for i in keep}
  if mode!='plain':trace.append({'frontier':frontier,'new':new,'beam':keep,'distances':[int(pool[i]) for i in keep]})
 return sorted(pool,key=lambda z:(pool[z],z))[:10],trace,ops
if a.corrupt:
 dx[:,0]+=32;cp.cuda.runtime.deviceSynchronize()
records=[]
# Ordinary timing and diagnostics are separate, so event/capture overhead never pollutes wall measurements.
for beam in protocol['custom_beams']:
 refs=[walk(i,beam,'cpu')[:2] for i in range(len(qids))]
 for w in range(3):walk(w%len(qids),beam,'plain')
 for rep in range(a.repeats):
  for qi,qid in enumerate(qids):
   if a.profile:cp.cuda.nvtx.RangePush(f'B_query_{int(qid)}')
   start=time.perf_counter();ids,tr,ops=walk(qi,beam,'plain');elapsed=time.perf_counter()-start
   if a.profile:cp.cuda.nvtx.RangePop()
   assert ids==refs[qi][0],('B reference mismatch',beam,int(qid))
   records.append({'path':'B','setting':beam,'query_id':int(qid),'repeat':rep,'e2e_s':elapsed,'recall':len(set(ids)&set(gt[qid]))/10})
 for qi,qid in ([] if a.profile else enumerate(qids)):
  ids,tr,ops=walk(qi,beam,'diag');assert (ids,tr)==refs[qi],('B diagnostic reference mismatch',beam,int(qid))
  (out/f'B-{beam}-{int(qid)}.json').write_text(json.dumps({'answer':ids,'steps':tr,'ops':ops}))
 print('B',beam,'done',flush=True);(out/'samples.json').write_text(json.dumps(records))
# Native official search with shared graph, reusable stream/resources/buffers.
ni=cp.empty((1,10),dtype='uint32');nd=cp.empty((1,10),dtype='float32')
for itopk in protocol['native_itopk']:
 params=cagra.SearchParams(itopk_size=itopk)
 def native(qi):return cagra.search(params,idx,dq[qi:qi+1],10,neighbors=ni,distances=nd,resources=handle)
 for _ in range(3):native(0);handle.sync()
 for rep in range(a.repeats):
  for qi,qid in enumerate(qids):
   if a.profile:cp.cuda.nvtx.RangePush(f'A_query_{int(qid)}')
   start=time.perf_counter();native(qi);handle.sync();ids=ni.get()[0].tolist();elapsed=time.perf_counter()-start
   if a.profile:cp.cuda.nvtx.RangePop()
   records.append({'path':'A','setting':itopk,'query_id':int(qid),'repeat':rep,'e2e_s':elapsed,'recall':len(set(ids)&set(gt[qid]))/10})
 gpu=[]
 for qi,qid in ([] if a.profile else enumerate(qids)):
  b=cp.cuda.Event();e=cp.cuda.Event()
  with stream:
   stream.begin_capture();record_external(b,stream);native(qi);record_external(e,stream);captured=stream.end_capture();captured.launch(stream)
  e.synchronize();ids=ni.get()[0].tolist();gpu.append({'query_id':int(qid),'gpu_ns':cp.cuda.get_elapsed_time(b,e)*1e6,'answer':ids})
 (out/f'A-{itopk}-gpu.json').write_text(json.dumps(gpu));print('A',itopk,'done',flush=True);(out/'samples.json').write_text(json.dumps(records))
assert hashlib.sha256(cp.asarray(idx.graph).get().tobytes()).hexdigest()==gh
(out/'PASS').write_text('frozen graph and all B CPU/GPU step traces verified\n')
