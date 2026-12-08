"""Official CAGRA graph + custom paged traversal, performance pilot; uncalibrated memory model.
Real CUDA consumes bounded pages after EventLab/OnlineHbm completion permission.
No conversion of GPU wall time into model time; no performance claim.
"""
import argparse, hashlib, json, os, pathlib, subprocess, time
import numpy as np
import cupy as cp
import cuvs
from cuvs.neighbors import cagra

ap=argparse.ArgumentParser();ap.add_argument('--server',required=True);ap.add_argument('--out',required=True);ap.add_argument('--n',type=int,default=1000000);ap.add_argument('--queries',type=int,default=8);ap.add_argument('--corrupt',action='store_true');ap.add_argument('--dataset',required=True)
a=ap.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
assert a.n in (4096,16384,1000000) and 1<=a.queries<=16
def vecs(path,dtype):
 arr=np.memmap(path,dtype='int32',mode='r');dim=int(arr[0]);arr=arr.reshape(-1,dim+1)
 assert np.all(arr[:,0]==dim)
 return np.ascontiguousarray(arr[:,1:].view(dtype))
base=pathlib.Path(a.dataset)
x=vecs(base/'sift_base.fvecs','float32');queries=vecs(base/'sift_query.fvecs','float32');official=vecs(base/'sift_groundtruth.ivecs','int32')
assert x.shape==(1000000,128) and queries.shape==(10000,128) and official.shape[0]==10000
assert np.all(x==np.floor(x)) and np.all(x>=0) and np.all(x<=255)
qids=np.arange(a.queries)* (10000//a.queries);q=queries[qids];truth=official[qids,:10]
# Independent exact integer check of the selected official GT, allowing distance ties.
xi=x.astype('int32');norm=(xi*xi).sum(axis=1,dtype='int64')
for qq,gt in zip(q,truth):
 z=qq.astype('int32');dist=norm+(z*z).sum(dtype='int64')-2*(xi@z).astype('int64')
 assert np.array_equal(np.sort(dist[gt]),np.sort(np.partition(dist,9)[:10]))
del xi,norm
build_start=time.perf_counter();dx=cp.asarray(x);idx=cagra.build(cagra.IndexParams(metric='sqeuclidean',graph_degree=32,intermediate_graph_degree=64,build_algo='nn_descent'),dx)
cp.cuda.runtime.deviceSynchronize();build_seconds=time.perf_counter()-build_start
graph=cp.asarray(idx.graph).get().astype('uint32');assert graph.shape==(a.n,32) and graph.max()<a.n
_,native=cagra.search(cagra.SearchParams(itopk_size=128),idx,cp.asarray(q),10);native=cp.asarray(native).get()
# Synchronous host-observed API time, resident input/output; not kernel-only time.
bench=[]
for itopk in (128,512):
 params=cagra.SearchParams(itopk_size=itopk)
 # Whole official query set, outside the timed segment.
 answers=[]
 for off in range(0,10000,256):
  dd,ii=cagra.search(params,idx,cp.asarray(queries[off:off+256]),10)
  answers.extend(cp.asarray(ii).get().tolist())
 quality=float(np.mean([len(set(u)&set(v))/10 for u,v in zip(answers,official[:,:10])]))
 (out/f'native-{itopk}-ids.json').write_text(json.dumps(answers))
 for batch in (1,32,256):
  dq=cp.asarray(queries[:1024]);samples=[]
  for _warm in range(3):
   dd,ii=cagra.search(params,idx,dq[:batch],10);cp.cuda.runtime.deviceSynchronize()
  for repeat in range(3):
   for off in range(0,128 if batch==1 else 1024,batch):
    inp=dq[off:off+batch];cp.cuda.runtime.deviceSynchronize();t=time.perf_counter()
    dd,ii=cagra.search(params,idx,inp,10);cp.cuda.runtime.deviceSynchronize()
    samples.append(time.perf_counter()-t)
  bench.append({'itopk':itopk,'batch':batch,'seconds':samples,'official_10000_recall':quality,'qps':batch/float(np.mean(samples))})
print(json.dumps({'build_seconds':build_seconds,'native_benchmark':bench}),flush=True)
np.savez(out/'inputs.npz',query_ids=qids,queries=q,truth=truth,native=native)
raw=np.concatenate([x.view('uint8').ravel(),graph.view('uint8').ravel()]);assert len(raw)%4096==0
np.save(out/'graph.npy',graph);del idx,dx;cp.get_default_memory_pool().free_all_blocks()
def recall(ids):return float(np.mean([len(set(u)&set(v))/10 for u,v in zip(ids,truth)]))

class Pages:
 def __init__(self,frames):
  self.frames=cp.empty((frames,4096),dtype='uint8');self.capacity=frames;self.reads=0;self.batches=0;self.model_ps=0;self.wait_seconds=0.;self.copy_seconds=0.
  self.log=(out/f'frames-{frames}-wire.jsonl').open('w');self.err=(out/f'frames-{frames}-server.stderr').open('w')
  self.p=subprocess.Popen([a.server,str(len(raw)//4096),str(frames)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
  assert self.p.stdout.readline().strip()==f'READY {len(raw)//4096} {frames}'
 def load(self,pages):
  assert 0<len(pages)<=self.capacity
  t=time.perf_counter();self.p.stdin.write(' '.join(map(str,pages))+'\n');self.p.stdin.flush()
  fields=self.p.stdout.readline().split();assert len(fields)==3 and fields[0]=='DONE' and int(fields[2])==len(pages),fields
  self.wait_seconds+=time.perf_counter()-t;t=time.perf_counter()
  self.model_ps=int(fields[1]);self.reads+=len(pages);self.batches+=1
  for slot,page in enumerate(pages):self.frames[slot].set(raw[page*4096:(page+1)*4096])
  ready=cp.cuda.Event();ready.record();ready.synchronize();self.copy_seconds+=time.perf_counter()-t
  self.log.write(json.dumps({'pages':pages,'model_complete_ps':self.model_ps,'cuda_copy_completed':True})+'\n')
 def rows(self,ids,adj=False,query=None):
  offset=x.nbytes if adj else 0;stride=128 if adj else 512;groups={}
  for ident in ids:
   addr=offset+int(ident)*stride;groups.setdefault(addr//4096,[]).append((int(ident),(addr%4096)//stride))
  result={};pages=list(groups)
  for lo in range(0,len(pages),self.capacity):
   batch=pages[lo:lo+self.capacity];self.load(batch)
   for slot,page in enumerate(batch):
    members=groups[page];positions=cp.asarray([p for _,p in members]);matrix=self.frames[slot].view('uint32' if adj else 'float32').reshape(32,32) if adj else self.frames[slot].view('float32').reshape(8,128)
    if adj:values=matrix[positions].get()
    else:values=cp.sum((matrix[positions]-cp.asarray(query))**2,axis=1).get()
    for (ident,_),value in zip(members,values):result[ident]=value
   consumed=cp.cuda.Event();consumed.record();consumed.synchronize()
  return result
 def close(self):
  self.p.stdin.write('QUIT\n');self.p.stdin.flush();self.p.stdin.close();assert self.p.wait(timeout=30)==0
  self.log.close();self.err.close();del self.frames;cp.get_default_memory_pool().free_all_blocks()

def walk(qq,pages=None):
 pool={};visited=set();expanded=set();trace=[]
 def scores(ids):
  if pages:return pages.rows(ids,query=qq)
  return {i:int(sum((int(u)-int(v))**2 for u,v in zip(x[i],qq))) for i in ids}
 seeds=[0,a.n//4,a.n//2,3*a.n//4];pool.update(scores(seeds));visited.update(seeds)
 for step in range(64):
  frontier=[i for i in sorted(pool,key=lambda z:(pool[z],z)) if i not in expanded][:4]
  if not frontier:break
  neighbors=pages.rows(frontier,adj=True) if pages else {i:graph[i] for i in frontier}
  new=sorted({int(j) for i in frontier for j in neighbors[i]}-visited)
  expanded.update(frontier);visited.update(new)
  if new:pool.update(scores(new))
  keep=sorted(pool,key=lambda z:(pool[z],z))[:64];pool={i:pool[i] for i in keep}
  trace.append({'frontier':frontier,'new':new,'beam':keep,'distances':[int(pool[i]) for i in keep]})
 return sorted(pool,key=lambda z:(pool[z],z))[:10],trace

refs=[walk(qq) for qq in q];results=[]
# Actual wrong backing bytes, not a forged success flag. Reference stays intact.
if a.corrupt:raw[:x.nbytes].view('float32')[:]+=32
for frames in (8,):
 setup=time.perf_counter();p=Pages(frames);setup=time.perf_counter()-setup;answers=[];query_timings=[]
 try:
  for qi,qq in enumerate(q):
   t=time.perf_counter();m=p.model_ps;ans,trace=walk(qq,p);elapsed=time.perf_counter()-t
   query_timings.append({'query':qi,'wall_seconds':elapsed,'memory_model_ps':p.model_ps-m});assert (ans,trace)==refs[qi],f'CPU/GPU graph divergence query {qi}'
   answers.append(ans)
   (out/f'frames-{frames}-query-{qi}.json').write_text(json.dumps({'answer':ans,'steps':trace}))
  result={'query_timings':query_timings,'server_setup_seconds':setup,'server_wait_seconds':p.wait_seconds,'copy_seconds':p.copy_seconds,'frames':frames,'page_window':frames,'frame_bytes':frames*4096,'page_reads':p.reads,'batches':p.batches,'model_end_ps':p.model_ps,'recall_at_10':recall(answers),'all_expansion_steps_match_cpu':True}
  results.append(result);print(json.dumps(result),flush=True)
 finally:p.close()
report={'build_seconds':build_seconds,'native_benchmark':bench,'n':a.n,'dimension':128,'dataset':'SIFT1M','query_ids':qids.tolist(),'queries':a.queries,'cuvs':cuvs.__version__,'graph_sha256':hashlib.sha256(graph.tobytes()).hexdigest(),'native_cagra_recall_at_10':recall(native),'paged':results,'payload_sidecar':True,'gpu_memory_kind':'GDDR6','hbm_model':'OnlineHbm bounded FCFS per PC; refresh off','hbf_model':'EventLab payload-v3; finite Core 16 B/ns; all Regular; 2.72 us sense assumption','search':'custom deterministic beam64 on official CAGRA graph; not native CAGRA kernel','gpu_time_in_model':False,'performance_ready':False}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS graph page functional closure',flush=True)
