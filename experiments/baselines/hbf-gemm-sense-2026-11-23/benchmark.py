import socket,os,sys,json,time,hashlib,threading,subprocess,ctypes as C
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;BASE=P.parent
os.chdir(BASE/'hbf-cutlass-2026-11-19')
sys.path.insert(0,str(BASE/'hbf-official-topk-2026-11-20'))
import bench_direct as m
np=m.np;cp=m.cp
cp.get_default_memory_pool().set_limit(size=28*1024**3)
m.cl=m.bind(str(BASE/'hbf-gemm-issue-2026-11-20/libcache.so'));m.cl.set_carveout.argtypes=[C.c_int];m.cl.set_carveout(50)
data=np.load(BASE/'hbf-cuvs-batch-2026-11-20/queries4096.npz');queries=data['queries'];gt=data['gt'];ref=np.load(BASE/'hbf-cuvs-batch-2026-11-20/reference_answers.npy')
landing=[cp.empty(256*1024**2,'u1'),cp.empty(256*1024**2,'u1')]
assert m.X.nbytes+sum(z.nbytes for z in landing)<=8*1024**3
sources={}
s=m.s.replace('B=2048;','B=len(q);').replace(' return ans,dict('," globals()['LAST_ROUTES']=cp.asnumpy(routes)\n return ans,dict(")
exec(s,m.__dict__);sources['monolithic_generated.py']=s
s=(BASE/'hbf-list-pipeline-2026-11-20/generated_pipeline.py').read_text().replace('B=2048;','B=len(q);')
s=s.replace(' plans=[]',' plans=[];plan_bounds=[]').replace('  plans.append(',"  plan_bounds.append([int(lo),int(hi)])\n  plans.append(")
s=s.replace(' return ans,dict('," globals()['LAST_ROUTES']=cp.asnumpy(routes)\n return ans,dict(list_groups=plan_bounds,")
exec(s,m.__dict__);sources['segmented_generated.py']=s
for n,s in sources.items():(P/n).write_text(s)
inputs=[BASE/'hbf-gemm-issue-2026-11-20/libcache.so',BASE/'hbf-official-topk-2026-11-20/libdirect.so',BASE/'hbf-cutlass-2026-11-19/test2048.npz',BASE/'hbf-cuvs-batch-2026-11-20/queries4096.npz']
manifest=dict(data='Text2Image10M D200 FP32',index='original IVF4096',nprobe=256,k=10,queries=4096,batches=[64,128,256,512,1024,2048,4096],repetitions=3,gemm='original libcache.so cfg1 CTA64x128 FP32 SIMT carveout50',selection='original libdirect.so direct_mode3 chunk0 whole-list cuVS distributed32',gpu_budget=32*1024**3,raw_budget=8*1024**3,raw_allocated=m.X.nbytes+sum(z.nbytes for z in landing),raw_corpus_bytes=8000000000,staging_bytes=sum(z.nbytes for z in landing),tf32=os.environ.get('NVIDIA_TF32_OVERRIDE'),sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},source_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},scope='Same kernels and original index; segmented variant only partitions list task ranges. GPU timings resident; cold HBF ingress modeled separately with measured page-scatter cost. All traces/counting/plots remote.')
(P/'protocol.json').write_text(json.dumps(manifest,indent=2));(P/'traces').mkdir(exist_ok=True);(P/'answers').mkdir(exist_ok=True)
monitor=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  monitor.append(dict(time=time.time(),output=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True).stdout));stop.wait(2)
thread=threading.Thread(target=sample,daemon=True);thread.start()
rows=[]
for rep in range(3):
 for B in ([2048,64,128,256,512,1024,4096] if rep%2==0 else [4096,1024,512,256,128,64,2048]):
  cp.get_default_memory_pool().free_all_blocks();m.q=queries[:B]
  for _ in range(2):m.run_cut(1,False,direct_mode=3,chunk=0);m.pipeline(groups=4,overlap=False)
  for start in range(0,4096,B):
   m.q=queries[start:start+B];routes={}
   for mode in (['mono','seg'] if rep%2==0 else ['seg','mono']):
    ans,r=m.run_cut(1,False,direct_mode=3,chunk=0) if mode=='mono' else m.pipeline(groups=4,overlap=False)
    assert np.array_equal(np.sort(ans,axis=1),np.sort(ref[start:start+B],axis=1)),(rep,B,start,mode)
    free,total=cp.cuda.runtime.memGetInfo();assert total-free<32*1024**3
    r.update(rep=rep,B=B,start=start,mode=mode,sampled_device_bytes=total-free,raw_allocated=manifest['raw_allocated'],recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(ans,gt[start:start+B])])))
    rows.append(r);routes[mode]=m.LAST_ROUTES.copy()
    if rep==0:
     np.save(P/f'answers/{mode}_B{B}_{start}.npy',ans)
     if mode=='seg':(P/f'traces/B{B}_{start}.json').write_text(json.dumps(dict(list_groups=r['list_groups'])))
   assert np.array_equal(np.sort(routes['mono'],axis=1),np.sort(routes['seg'],axis=1))
   if rep==0:np.save(P/f'traces/routes_B{B}_{start}.npy',routes['mono'])
  (P/'gpu_rows.json').write_text(json.dumps(rows));print('GPU',rep,B,flush=True)
# Actual route-derived page intervals; independently verify bitmap count via interval union.
copy=cp.RawKernel(r'''extern "C" __global__ void scatter_pages(const unsigned*s,unsigned*d,const unsigned*pages,int n){int p=blockIdx.x;if(p<n)for(int j=threadIdx.x;j<1024;j+=blockDim.x)d[(unsigned long long)pages[p]*1024+j]=s[(unsigned long long)p*1024+j];}''','scatter_pages')
TOTAL=1953125;hostpages=m.host[:10000000].view('u1').reshape(TOTAL,4096);traces=[]
for B in [64,128,256,512,1024,2048,4096]:
 retained=np.zeros(TOTAL,bool)
 for start in range(0,4096,B):
  route=np.load(P/f'traces/routes_B{B}_{start}.npy');ls=np.unique(route);group_meta=json.loads((P/f'traces/B{B}_{start}.json').read_text());seen=np.zeros(TOTAL,bool);groups=[];intervals=[]
  for lo,hi in group_meta['list_groups']:
   mask=np.zeros(TOTAL,bool)
   for li in ls[(ls>=lo)&(ls<hi)]:
    a=int(m.offsets[li])*800//4096;z=(int(m.offsets[li]+m.sizes[li])*800+4095)//4096;mask[a:z]=True;intervals.append((a,z))
   pages=np.flatnonzero(mask&~seen).astype('u4');seen|=mask;newpages=pages[~retained[pages]];chunks=[]
   for off in range(0,len(pages),65536):
    pp=pages[off:off+65536];n=len(pp);src=landing[0][:n*4096];src.set(hostpages[pp].reshape(-1));ids=cp.asarray(pp)
    copy((n,),(256,),(src.view('u4'),m.X.view('u4'),ids,n));cp.cuda.get_current_stream().synchronize();tt=[]
    for _ in range(3):
     a=cp.cuda.Event();z=cp.cuda.Event();a.record();copy((n,),(256,),(src.view('u4'),m.X.view('u4'),ids,n));z.record();z.synchronize();tt.append(float(cp.cuda.get_elapsed_time(a,z)))
    chunks.append(dict(begin=off,end=off+n,copy_ms=float(np.median(tt))))
   groups.append(dict(lo=lo,hi=hi,pages=len(pages),persistent_new_pages=len(newpages),chunks=chunks))
   pages.tofile(P/f'traces/pages_B{B}_{start}_g{len(groups)-1}.bin')
   newpages.tofile(P/f'traces/new_B{B}_{start}_g{len(groups)-1}.bin')
  intervals.sort();last=-1;union=0
  for a,z in intervals:union+=max(0,z-max(a,last));last=max(last,z)
  assert union==int(seen.sum())==sum(g['pages'] for g in groups)
  new=int(np.count_nonzero(seen&~retained));assert new==sum(g['persistent_new_pages'] for g in groups);retained|=seen
  tr=dict(B=B,start=start,lists=len(ls),cold_pages=union,persistent_new_pages=new,retained_pages=int(retained.sum()),groups=groups)
  traces.append(tr);(P/f'traces/plan_B{B}_{start}.json').write_text(json.dumps(tr))
 print('PAGE_COPY',B,flush=True)
(P/'page_trace_summary.json').write_text(json.dumps(traces))
m.q=queries[:2048];ans,r=m.run_cut(1,False,direct_mode=3,chunk=0);assert np.array_equal(np.sort(ans,axis=1),np.sort(ref[:2048],axis=1))
stop.set();thread.join();(P/'gpu_monitor.json').write_text(json.dumps(monitor))
for p in inputs:assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['sha256'][str(p)]
(P/'gpu_complete.json').write_text(json.dumps(dict(complete=True,rows=len(rows),trace_batches=len(traces),page_copy_readback_top10_match=True,raw_budget_pass=True,sources_unchanged=True)))
print('GPU AND TRACE COMPLETE',flush=True)
