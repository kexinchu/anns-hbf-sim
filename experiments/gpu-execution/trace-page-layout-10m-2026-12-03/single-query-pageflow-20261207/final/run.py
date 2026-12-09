import os,sys,json,time,subprocess,ctypes,hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent;os.environ.update(CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
UUID='GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80'
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 for line in s.splitlines():
  u,p=line.split(',');assert u.strip()!=UUID or int(p)==os.getpid(),s
 return s
guard()
import cupy as cp
full_backing='--full-backing' in sys.argv
cp.get_default_memory_pool().set_limit(size=(16 if full_backing else 1)<<30)
mod=cp.RawModule(path=str(P/'resident.cubin'),enable_cooperative_groups=True);fn=mod.get_function('resident')
cudart=ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so');cudart.cudaEventRecordWithFlags.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint]
def rec(e,s):assert cudart.cudaEventRecordWithFlags(e.ptr,s.ptr,1)==0
R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');N=10000000;NP=(N+2)//3
cache=cp.empty((16384,1024),'u4');slots=cp.empty(NP,'i4');flags=cp.empty(N,'u4');scores=cp.empty(N,'f4');pe=cp.empty(NP,'u4');tasks=cp.empty(1024,'u4');nav=cp.empty(4096,'u4');best=cp.empty(256,'u8');state=cp.empty(64,'u4');stamps=cp.empty(1032,'u8');trace=cp.empty((128,5504),'u4');pt=cp.empty((16384,5),'u8');pi=cp.empty(16384,'u4');source_map=cp.empty(NP,'i4')
summary=[];gates=[];outdir=P/'results';outdir.mkdir(exist_ok=True)
profile='--profile' in sys.argv;small='--small' in sys.argv
gate_only='--gate-only' in sys.argv
if not gate_only:
 approved=json.loads((P/'gate_approval.json').read_text());assert approved['pass_']
suffix='_full' if full_backing else ''
if full_backing:
 guard();free,total=cp.cuda.runtime.memGetInfo();assert free>24*(1<<30)
 fullsource=cp.empty((NP,1024),'u4');source_map[:]=cp.arange(NP,dtype='i4');last_layout=None;backend_records=[]
 meta=json.loads((R/'inputs.json').read_text());X=np.memmap(meta['base'],'f4',mode='r',shape=(25000000,200));G=np.memmap(meta['graph'],'u4',mode='r',shape=(N,64))

from numeric import cpu_scores
FIX=Path("/dev/shm/single-query-resident-kec-20261207/fixtures")
assert full_backing
for mode in (os.environ.get('PROFILE_MODES','B').split(',') if profile else os.environ.get('RUN_MODES','A,Ac,B,C').split(',')):
 layoutname='layout_train_paths.npz' if mode=='C' else 'layout_graph_bnp.npz'
 layout=np.load(R/layoutname);inv=cp.asarray(layout['inv']);modeid=['A','Ac','B','C'].index(mode)
 if full_backing and last_layout!=layoutname:
  perm=layout['perm'];sha=hashlib.sha256();startload=time.perf_counter()
  for lo in range(0,NP,8192):
   hi=min(lo+8192,NP);h=np.zeros((hi-lo,1024),'u4');ids=np.full((hi-lo)*3,0xffffffff,'u4');ids[:min(N,hi*3)-lo*3]=perm[lo*3:min(N,hi*3)];ids=ids.reshape(-1,3);h[:,1016:1019]=ids
   for lane in range(3):
    valid=ids[:,lane]<N;v=ids[valid,lane];h[valid,lane*264:lane*264+200]=X[v].view('u4');h[valid,lane*264+200:lane*264+264]=G[v]
   sha.update(h);fullsource[lo:hi].set(h);cp.cuda.get_current_stream().synchronize()
   if lo%(8192*32)==0:guard();print('BACKING',layoutname,hi,NP,flush=True)
  backend_records.append(dict(layout=layoutname,pages=NP,bytes=fullsource.nbytes,sha256=sha.hexdigest(),load_seconds=time.perf_counter()-startload));(P/('backend_full_profile.json' if profile else 'backend_full.json')).write_text(json.dumps(backend_records,indent=2));last_layout=layoutname;print('BACKING_READY',layoutname,flush=True)
 for qi in range(1 if profile else int(os.environ.get("NQUERY","8"))):
  tag=f'{mode}_{qi}';ref=json.loads((FIX/(tag+'_ref.json')).read_text());query=np.load(FIX/(tag+'_query.npy'));q=cp.asarray(query);source=fullsource
  L=int(os.environ.get('SEARCH_L',ref['L']))
  assert L<=256
  def reset():
   slots.fill(-1);flags.fill(0);pe.fill(0);state.fill(0);stamps.fill(0)
  def launch(path,detail):
   fn((9,),(256,),(source,source_map,inv,q,cache,slots,flags,scores,pe,tasks,nav,best,state,stamps,trace,pt,pi,np.int32(N),np.int32(modeid),np.int32(L),np.int32(path),np.int32(detail)))
  for path in ([0,4,6,7,8,9] if profile else [[0,4,6,7,8,9][(qi+modeid+j)%6] for j in range(6)]):
   name=['ffma','mma','half2','split2','split4','candidate2','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc'][path]
   guard()
   if profile:
    reset();cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePush(tag+'_'+name);launch(path,0);cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePop();assert int(state[9].get())==0;continue
   reset();launch(path,1);cp.cuda.runtime.deviceSynchronize()
   st=state.get();ts=stamps.get();tr=trace.get();pgt=pt[:int(st[6])].get();pg=pi[:int(st[6])].get();ans=best[:10].get().astype('u4').tolist()
   assert st[9]==0,(tag,name,st.tolist())
   rounds=[i for i in range(128) if ts[8+i*8+1]>0];assert rounds==list(range(len(rounds)))
   scored=set()
   for i in rounds:
    a=tr[i];scored.update(map(int,a[32:32+int(a[1])]))
   if modeid:
    for pid in pg:scored.update(map(int,perm[int(pid)*3:min(N,int(pid)*3+3)]))
   ids=np.array(sorted(scored),'u4');gpu=scores[cp.asarray(ids)].get();xx=np.asarray(X[ids]);expect=cpu_scores(xx,query,path==2)
   if path in [0,6,8]:assert np.array_equal(gpu,expect),(tag,name,'cpu arithmetic',float(np.max(np.abs(gpu-expect))))
   else:assert np.allclose(gpu,expect,atol=2e-5,rtol=2e-5),(tag,name,'mma numerical',float(np.max(np.abs(gpu-expect))))
   assert np.isfinite(gpu).all();assert len(ids)==int(st[7]),(tag,name,'scorecount',len(ids),st[7])
   scoremap=dict(zip(map(int,ids),map(float,gpu)))
   # Independent CPU reconstruction of candidate admission, cache behavior and ordering.
   discovered=set();expanded=set();loaded=set();prior=[];computed=set()
   invcpu=layout['inv']
   for i in rounds:
    a=tr[i];np0,nn,nt,nb=map(int,a[:4]);parents=[]
    if i:
     parents=[v for v in prior if v not in expanded][:16];expanded.update(parents)
    assert list(map(int,a[16:16+np0]))==parents,(tag,name,i,'parents')
    raw=list(range(0,N,N//4)) if not i else G[parents].reshape(-1).tolist()
    required=set(int(v) for v in raw if int(v)<N and int(v) not in discovered)
    taskset={int(invcpu[v])//3 for v in required};fresh=taskset-loaded;loaded|=fresh
    expectednav=set(required)
    freshnodes={int(v) for p in fresh for v in perm[p*3:min(N,p*3+3)]}
    if modeid>=2:expectednav|=freshnodes-discovered
    if modeid:computed|=freshnodes
    computed|=expectednav
    assert set(map(int,a[32:32+nn]))==expectednav,(tag,name,i,'nav')
    assert set(map(int,a[4128:4128+nt]))==taskset,(tag,name,i,'tasks')
    assert set(map(int,pg[pgt[:,4]==i]))==fresh,(tag,name,i,'fresh')
    discovered|=expectednav
    prior=sorted(set(prior)|expectednav,key=lambda v:(-scoremap[v],v))[:L]
    assert list(map(int,a[5152:5152+nb]))==prior,(tag,name,i,'ranking')
    assert ts[8+i*8]<=ts[8+i*8+1]<=ts[8+i*8+2]<=ts[8+i*8+3]
    rr=pgt[pgt[:,4]==i]
    if len(rr):assert rr[:,3].max()<=ts[8+i*8+2]
    if i:assert ts[8+i*8+1]>=ts[8+(i-1)*8+3]
   assert loaded==set(map(int,pg)) and computed==scored
   navigation_answers=prior[:10]
   endpoint=cpu_scores(np.asarray(X[np.array(prior)]),query,False)
   final_expected=[v for _,v in sorted(zip(-endpoint,prior))][:10]
   assert ans==final_expected;assert all(v in expanded for v in prior)
   assert np.all(pgt[:,:3]<=pgt[:,1:4])
   g=dict(tag=tag,mode=mode,qi=qi,kernel=name,L=L,pass_=True,answers=ans,recall=len(set(ans)&set(ref['groundtruth']))/10,rounds=len(rounds),pages=int(st[6]),scores=int(st[7]),max_error_cpu=float(np.max(np.abs(gpu-expect))),old_answers_match=ans==ref['answers'],navigation_answers=navigation_answers,navigation_recall=len(set(navigation_answers)&set(ref['groundtruth']))/10,final_rescore_us=(int(ts[3])-int(ts[2]))/1000)
   gates.append(g);(P/'gates_full.json').write_text(json.dumps(gates,indent=2))
   np.savez_compressed(outdir/(tag+'_'+name+'_gate.npz'),state=st,stamps=ts,trace=tr[:len(rounds)],page_times=pgt,page_ids=pg,score_ids=ids,scores=gpu,cpu_scores=expect)
   if gate_only:
    print("GATE",tag,name,"recall",g["recall"],"pages",g["pages"],flush=True);continue
   # Each graph launch is one query; reset and query-conversion costs remain included.
   stream=cp.cuda.Stream(non_blocking=True)
   with stream:
    reset();launch(path,0);stream.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();stream.begin_capture();rec(start,stream);reset();launch(path,0);rec(end,stream);graph=stream.end_capture()
    for repeat in range(9):
     guard();wall=time.perf_counter_ns();graph.launch(stream);stream.synchronize();wall_us=(time.perf_counter_ns()-wall)/1000
     elapsed=cp.cuda.get_elapsed_time(start,end)*1000
     returned=best[:10].get().astype('u4').tolist();st=state.get();ts=stamps.get();pgt=pt[:int(st[6])].get();pg=pi[:int(st[6])].get()
     assert st[9]==0 and returned==ans,(tag,name,'timing correctness')
     rr=[]
     for i in rounds:
      row=pgt[pgt[:,4]==i];rr.append(dict(round=i,round_start_us=(int(ts[8+i*8])-int(ts[0]))/1000,publish_us=(int(ts[8+i*8+1])-int(ts[0]))/1000,workers_done_us=(int(ts[8+i*8+2])-int(ts[0]))/1000,merge_done_us=(int(ts[8+i*8+3])-int(ts[0]))/1000,first_read_us=None if not len(row) else (int(row[:,0].min())-int(ts[0]))/1000,new_pages=len(row)))
     rowg=dict(g);rowg['final_rescore_us']=(int(ts[3])-int(ts[2]))/1000
     summary.append(dict(**rowg,repeat=repeat,device_including_reset_us=elapsed,resident_us=(int(ts[1])-int(ts[0]))/1000,host_response_us=wall_us,requests=rr))
   (P/'timing_full.json').write_text(json.dumps(summary,indent=2));print('PASS',tag,name,'recall',g['recall'],'resident_us',summary[-1]['resident_us'],flush=True)
  del q
 guard()
(P/('resources_profile.json' if profile else 'resources_full.json')).write_text(json.dumps(dict(grid_ctas=9,threads=256,workers=8,page_credits=32,active_page_cache_bytes=cache.nbytes,source_bytes=fullsource.nbytes,device_pool_live_bytes=cp.get_default_memory_pool().used_bytes(),kernel_attributes=fn.attributes,full_backing=True,physical_HBF=False),indent=2))
guard()
