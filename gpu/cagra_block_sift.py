"""Trace-driven CUDA/HBF/HBM service envelope; never simulator-wall QPS."""
import argparse, hashlib, json, math, pathlib, subprocess, time, os
import numpy as np
import cupy as cp
from cuda_clock import record_external

ap=argparse.ArgumentParser()
ap.add_argument('--server',required=True);ap.add_argument('--dataset',required=True)
ap.add_argument('--graph',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--width',type=int,default=1);ap.add_argument('--copage',action='store_true');ap.add_argument('--queries',type=int,default=64);ap.add_argument('--corrupt',action='store_true')
a=ap.parse_args();assert a.width in (1,4,8,16);assert 1<=a.queries<=64
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
def vecs(path,dtype):
 raw=np.memmap(path,dtype='int32',mode='r');d=int(raw[0]);raw=raw.reshape(-1,d+1)
 assert np.all(raw[:,0]==d)
 return np.ascontiguousarray(raw[:,1:].view(dtype))
base=pathlib.Path(a.dataset);x=vecs(base/'sift_base.fvecs','float32');qs=vecs(base/'sift_query.fvecs','float32');gt=vecs(base/'sift_groundtruth.ivecs','int32')
graph=np.load(a.graph);assert x.shape==(1000000,128) and graph.shape==(1000000,32) and graph.max()<len(x)
assert np.all(x==x.astype('int32')) and x.min()>=0 and x.max()<=255
qids=np.arange(a.queries)*10000//a.queries;q=qs[qids];truth=gt[qids,:10]
# Independent exact integer full-database boundary check, not the graph walker.
xi=x.astype('int32');norm=(xi*xi).sum(1,dtype='int64')
for qq,ids in zip(q,truth):
 z=qq.astype('int32');assert z.min()>=0 and z.max()<=255 and np.array_equal(z,qq)
 dist=norm+(z*z).sum(dtype='int64')-2*(xi@z).astype('int64')
 assert np.array_equal(np.sort(dist[ids]),np.sort(np.partition(dist,9)[:10]))
del xi,norm
raw=np.concatenate([x.view('uint8').ravel(),graph.view('uint8').ravel()])
kernel=cp.RawKernel(r'''
extern "C" __global__ void consume(const unsigned char* f,const int* slots,const int* rows,int n,const float* q,float* scores,unsigned int* neighbors,int adj){
 int t=blockDim.x*blockIdx.x+threadIdx.x;
 if(adj){if(t>=n*32)return;int i=t/32,j=t%32;neighbors[t]=((const unsigned int*)(f+slots[i]*4096))[rows[i]*32+j];}
 else {if(t>=n)return;const float* v=(const float*)(f+slots[t]*4096)+rows[t]*128;float s=0;for(int j=0;j<128;++j){float d=v[j]-q[j];s+=d*d;}scores[t]=s;}
}
''','consume')

class Pages:
 def __init__(self):
  self.frames=cp.zeros((8,4096),dtype='uint8');self.capacity=8
  self.reads=self.batches=self.model_ps=self.gpu_ps=0;self.wait_seconds=self.copy_seconds=0.
  self.log=(out/'wire.jsonl').open('w');self.err=(out/'server.stderr').open('w')
  self.p=subprocess.Popen([a.server,str(len(raw)//4096),'8','--cuda-envelope-v1'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
  assert self.p.stdout.readline().strip()==f'READY {len(raw)//4096} 8'
  # Compile and warm both branches outside every query and CUDA timing interval.
  z=cp.zeros(1,dtype='int32');qq=cp.zeros(128,dtype='float32');ss=cp.empty(1,dtype='float32');nn=cp.empty(32,dtype='uint32')
  for adj in (0,1):kernel((1,),(128,),(self.frames,z,z,np.int32(1),qq,ss,nn,np.int32(adj)))
  cp.cuda.runtime.deviceSynchronize()
 def exchange(self,line):
  t=time.perf_counter();self.p.stdin.write(line+'\n');self.p.stdin.flush();r=self.p.stdout.readline().split();self.wait_seconds+=time.perf_counter()-t
  assert r, 'server ended unexpectedly'
  return r
 def rows(self,ids,adj=False,query=None):
  offset=x.nbytes if adj else 0;stride=128 if adj else 512;groups={};result={}
  for ident in ids:
   addr=offset+int(ident)*stride;groups.setdefault(addr//4096,[]).append((int(ident),(addr%4096)//stride))
  pages=list(groups);dq=cp.asarray(query) if query is not None else cp.zeros(128,dtype='float32')
  for lo in range(0,len(pages),8):
   batch=pages[lo:lo+8];before=self.model_ps
   r=self.exchange('FETCH '+' '.join(map(str,batch)));assert r[0]=='FETCHED' and int(r[2])==len(batch)
   fetched=int(r[1]);assert fetched>=before
   t=time.perf_counter()
   for slot,page in enumerate(batch):self.frames[slot].set(raw[page*4096:(page+1)*4096])
   cp.cuda.runtime.deviceSynchronize();self.copy_seconds+=time.perf_counter()-t
   entries=[(i,slot,row) for slot,page in enumerate(batch) for i,row in groups[page]]
   slots=cp.asarray([e[1] for e in entries],dtype='int32');rows=cp.asarray([e[2] for e in entries],dtype='int32');n=len(entries)
   scores=cp.empty(n,dtype='float32');neighbors=cp.empty((n,32),dtype='uint32')
   cp.cuda.runtime.deviceSynchronize();begin=cp.cuda.Event();end=cp.cuda.Event();stream=cp.cuda.Stream(non_blocking=True)
   count=n*32 if adj else n
   # Capture both timestamp events with the kernel: Python submission gaps are
   # outside the recorded interval. Compilation/allocation happened above.
   with stream:
    stream.begin_capture()
    record_external(begin,stream)
    kernel(((count+127)//128,),(128,),(self.frames,slots,rows,np.int32(n),dq,scores,neighbors,np.int32(adj)))
    record_external(end,stream)
    captured=stream.end_capture()
    captured.launch(stream)
   end.synchronize();duration=max(0,math.ceil(cp.cuda.get_elapsed_time(begin,end)*1e9))
   r=self.exchange('CONSUME '+str(duration));assert r[0]=='CONSUMED' and len(r)==5
   start,mem_end,gpu_end,finish=map(int,r[1:]);assert start==fetched+1 and gpu_end==start+duration and finish==max(mem_end,gpu_end)
   self.model_ps=finish;self.gpu_ps+=duration;self.reads+=len(batch);self.batches+=1
   values=neighbors.get() if adj else scores.get()
   for e,v in zip(entries,values):result[e[0]]=v
   self.log.write(json.dumps({'pages':batch,'adjacency':adj,'previous_ps':before,'fetched_ps':fetched,'consume_start_ps':start,'hbm_read_end_ps':mem_end,'cuda_envelope_ps':duration,'cuda_end_ps':gpu_end,'finish_ps':finish,'serial_sensitivity_end_ps':mem_end+duration})+'\n')
  return result
 def close(self):
  self.p.stdin.write('QUIT\n');self.p.stdin.flush();self.p.stdin.close();assert self.p.wait(timeout=30)==0
  self.log.close();self.err.close()

def walk(qq,pages=None):
 pool={};visited=set();expanded=set();trace=[]
 def scores(ids):
  if pages:return pages.rows(ids,query=qq)
  return {i:int(sum((int(u)-int(v))**2 for u,v in zip(x[i],qq))) for i in ids}
 seeds=[0,len(x)//4,len(x)//2,3*len(x)//4];pool.update(scores(seeds));visited.update(seeds)
 for step in range(256):
  remaining=256-len(expanded)
  if remaining<=0:break
  ordered=[i for i in sorted(pool,key=lambda z:(pool[z],z)) if i not in expanded]
  frontier=ordered[:min(a.width,remaining)]
  if a.copage and frontier:
   page_ids={i//32 for i in frontier}
   frontier += [i for i in ordered if i not in frontier and i//32 in page_ids][:remaining-len(frontier)]
  if not frontier:break
  neighbors=pages.rows(frontier,adj=True) if pages else {i:graph[i] for i in frontier}
  new=sorted({int(j) for i in frontier for j in neighbors[i]}-visited)
  expanded.update(frontier);visited.update(new)
  if new:pool.update(scores(new))
  keep=sorted(pool,key=lambda z:(pool[z],z))[:64];pool={i:pool[i] for i in keep}
  trace.append({'frontier':frontier,'new':new,'beam':keep,'distances':[int(pool[i]) for i in keep]})
 return sorted(pool,key=lambda z:(pool[z],z))[:10],trace

refs=[walk(qq) for qq in q]
if a.corrupt:raw[:x.nbytes].view('float32')[:]+=32
# Recheck after CPU oracle preparation; never interrupt another GPU job.
visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
assert visible.startswith('GPU-'), 'use an explicit free device UUID'
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
(out/'gpu-processes-before.txt').write_text(processes)
for line in processes.splitlines():
 fields=[v.strip() for v in line.split(',')]
 if fields[0]==visible:assert int(fields[1])==os.getpid(),'GPU became busy during preparation'
setup=time.perf_counter();p=Pages();setup=time.perf_counter()-setup;records=[];answers=[]
try:
 for qi,qq in enumerate(q):
  t=time.perf_counter();prior=p.model_ps;pages_before=p.reads;batches_before=p.batches
  ids,trace=walk(qq,p);wall=time.perf_counter()-t
  assert (ids,trace)==refs[qi],f'CPU/GPU graph divergence query {qi}'
  answers.append(ids);row={'query_id':int(qids[qi]),'wall_seconds':wall,'unified_service_ps':p.model_ps-prior,'pages':p.reads-pages_before,'rounds':sum(len(v['frontier']) for v in trace),'search_batches':len(trace),'fetch_batches':p.batches-batches_before,'distance_evaluations':4+sum(len(v['new']) for v in trace),'width':a.width,'copage':a.copage,'recall':len(set(ids)&set(truth[qi]))/10}
  records.append(row);print(json.dumps(row),flush=True)
  (out/f'query-{int(qids[qi])}.json').write_text(json.dumps({'answer':ids,'steps':trace}))
finally:p.close()
(out/'report.json').write_text(json.dumps({'queries':records,'recall':float(np.mean([r['recall'] for r in records])),'server_wait_seconds':p.wait_seconds,'copy_seconds':p.copy_seconds,'setup_seconds':setup,'model_ps':p.model_ps,'cuda_envelope_ps':p.gpu_ps,'page_reads':p.reads,'batches':p.batches,'graph_sha256':hashlib.sha256(graph.tobytes()).hexdigest(),'protocol':'cuda-envelope-v1-max','cuda_timing':'events and kernel captured in one CUDA graph; excludes Python enqueue gaps','gpu':'A6000 GDDR6 empirical CUDA kernel envelope; not pure compute','model_assumption':'HBM read and CUDA envelope fully overlap after HBF/HBM write barrier','excluded_from_model':['CPU graph control','PCIe staging and result return','metadata construction and transfer'],'hardware_calibrated':False,'all_step_traces_match':True},indent=2))
