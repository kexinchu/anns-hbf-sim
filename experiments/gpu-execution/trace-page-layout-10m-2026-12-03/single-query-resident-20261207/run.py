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
suffix='_full' if full_backing else ''
if full_backing:
 guard();free,total=cp.cuda.runtime.memGetInfo();assert free>24*(1<<30)
 fullsource=cp.empty((NP,1024),'u4');source_map[:]=cp.arange(NP,dtype='i4');last_layout=None;backend_records=[]
 meta=json.loads((R/'inputs.json').read_text());X=np.memmap(meta['base'],'f4',mode='r',shape=(25000000,200));G=np.memmap(meta['graph'],'u4',mode='r',shape=(N,64))
if '--edge' in sys.argv:
 edge_results=[]
 for case in ['ties_dense','duplicate_self','missing_page']:
  n=128;payload=np.zeros(((n+2)//3,1024),'u4');payload[:,1016:1019]=0xffffffff
  for v in range(n):
   payload[v//3,1016+v%3]=v
   payload[v//3,(v%3)*264+200:(v%3)*264+264]=((np.arange(64)+v+1)%n if case!='duplicate_self' else np.full(64,v))
  source=cp.asarray(payload);inv=cp.arange(n,dtype='u4');q=cp.zeros(200,'f4');source_map.fill(-1);source_map[:len(payload)]=cp.arange(len(payload),dtype='i4')
  if case=='missing_page':source_map[0]=-1
  for modeid in range(4):
   for tensor in [0,1]:
    slots.fill(-1);flags.fill(0);pe.fill(0);state.fill(0);stamps.fill(0)
    fn((9,),(256,),(source,source_map,inv,q,cache,slots,flags,scores,pe,tasks,nav,best,state,stamps,trace,pt,pi,np.int32(n),np.int32(modeid),np.int32(16),np.int32(tensor),np.int32(1)))
    cp.cuda.runtime.deviceSynchronize();err=int(state[9].get());ans=list(map(int,cp.asnumpy(best[:int(state[10].get())]).astype('u4')))
    if case=='missing_page':assert err==13,(case,err)
    else:
     assert err==0,(case,err)
     expected=list(range(16)) if case=='ties_dense' else ([0,32,64,96] if modeid<2 else [0,1,2,30,31,32,63,64,65,96,97,98])
     assert ans==expected,(case,modeid,tensor,ans,expected)
    edge_results.append(dict(case=case,mode=modeid,tensor=tensor,error=err,answers=ans,pass_=True))
 (P/'edge_gates.json').write_text(json.dumps(edge_results,indent=2));guard();print('EDGE PASS',len(edge_results));sys.exit()
for mode in (['B'] if profile else ['A','Ac','B','C']):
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
 for qi in range(1 if profile else (2 if small else 8)):
  tag=f'{mode}_{qi}';ref=json.loads((P/'fixtures'/(tag+'_ref.json')).read_text());payload=np.load(P/'fixtures'/(tag+'_payload.npy'));pages=np.load(P/'fixtures'/(tag+'_pages.npy'));query=np.load(P/'fixtures'/(tag+'_query.npy'));source=fullsource if full_backing else cp.asarray(payload);q=cp.asarray(query)
  if not full_backing:source_map.fill(-1);source_map[cp.asarray(pages)]=cp.arange(len(pages),dtype='i4')
  cp.cuda.runtime.deviceSynchronize()
  assert ref['N']==N and ref['L']<=256 and len(pages)<=16384
  def reset():
   slots.fill(-1);flags.fill(0);pe.fill(0);state.fill(0);stamps.fill(0)
  def launch(tensor,detail):
   fn((9,),(256,),(source,source_map,inv,q,cache,slots,flags,scores,pe,tasks,nav,best,state,stamps,trace,pt,pi,np.int32(N),np.int32(modeid),np.int32(ref['L']),np.int32(tensor),np.int32(detail)))
  for tensor in [0,1]:
   guard();name='tensor' if tensor else 'simt'
   if profile:
    reset();cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePush(tag+'_'+name);launch(tensor,0);cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePop();assert int(state[9].get())==0;continue
   reset();launch(tensor,1);cp.cuda.runtime.deviceSynchronize();st=cp.asnumpy(state);ts=cp.asnumpy(stamps);tr=cp.asnumpy(trace);pgt=cp.asnumpy(pt[:int(st[6])]);pg=cp.asnumpy(pi[:int(st[6])]);answers=list(map(int,cp.asnumpy(best[:10]).astype('u4')))
   assert st[9]==0,(tag,name,'DEVICE_ERROR',st.tolist())
   rounds=[i for i in range(128) if ts[8+i*8+1]>0];assert len(rounds)==len(ref['paths']),(tag,name,'rounds',len(rounds),len(ref['paths']))
   assert answers==ref['answers'],(tag,name,'answers',answers,ref['answers'])
   assert int(st[6])==ref['pages'] and int(st[7])==ref['scores'],(tag,name,'counts',st.tolist(),ref['pages'],ref['scores'])
   for i,w in enumerate(ref['paths']):
    a=tr[i];np0,nn,nt,nb=map(int,a[:4]);assert list(map(int,a[16:16+np0]))==w['parents'],(tag,name,i,'parents')
    assert sorted(map(int,a[32:32+nn]))==w['nav'],(tag,name,i,'nav')
    assert list(map(int,a[5152:5152+nb]))==w['best'],(tag,name,i,'best')
    assert sorted(map(int,pg[pgt[:,4]==i]))==w['fresh'],(tag,name,i,'pages')
    assert ts[8+i*8]<=ts[8+i*8+1]<=ts[8+i*8+2]<=ts[8+i*8+3]
   assert np.all(pgt[:,0]<=pgt[:,1]) and np.all(pgt[:,1]<=pgt[:,2]) and np.all(pgt[:,2]<=pgt[:,3])
   # All task completions must precede the round's merge, and next publication follows prior merge.
   for i in rounds:
    rr=pgt[pgt[:,4]==i]
    if len(rr):assert rr[:,3].max()<=ts[8+i*8+2]
    if i:assert ts[8+i*8+1]>=ts[8+(i-1)*8+3]
   g=dict(tag=tag,kernel=name,pass_=True,answers=answers,recall=len(set(answers)&set(ref['groundtruth']))/10,rounds=len(rounds),pages=int(st[6]),scores=int(st[7]));gates.append(g);(P/('gates'+suffix+'.json')).write_text(json.dumps(gates,indent=2))
   np.savez(outdir/(tag+'_'+name+suffix+'_gate.npz'),state=st,stamps=ts,trace=tr[:len(rounds)],page_times=pgt,page_ids=pg)
   stream=cp.cuda.Stream(non_blocking=True)
   with stream:
    reset();launch(tensor,0);stream.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();stream.begin_capture();rec(start,stream);reset();launch(tensor,0);rec(end,stream);graph=stream.end_capture()
    for repeat in range(7):
     guard();wall=time.perf_counter_ns();graph.launch(stream);stream.synchronize();returned=cp.asnumpy(best[:10]);wall_us=(time.perf_counter_ns()-wall)/1000;us=cp.cuda.get_elapsed_time(start,end)*1000
     st=cp.asnumpy(state);ts=cp.asnumpy(stamps);pgt=cp.asnumpy(pt[:int(st[6])]);pg=cp.asnumpy(pi[:int(st[6])]);assert st[9]==0 and list(map(int,returned.astype('u4')))==ref['answers']
     rr=[]
     for i in rounds:
      row=pgt[pgt[:,4]==i];rr.append(dict(round=i,round_start_us=(int(ts[8+i*8])-int(ts[0]))/1000,workers_done_us=(int(ts[8+i*8+2])-int(ts[0]))/1000,publish_us=(int(ts[8+i*8+1])-int(ts[0]))/1000,first_read_us=None if not len(row) else (int(row[:,0].min())-int(ts[0]))/1000,last_score_us=None if not len(row) else (int(row[:,3].max())-int(ts[0]))/1000,merge_done_us=(int(ts[8+i*8+3])-int(ts[0]))/1000,new_pages=len(row)))
     summary.append(dict(**g,repeat=repeat,device_including_reset_us=us,resident_us=(int(ts[1])-int(ts[0]))/1000,host_response_us=wall_us,requests=rr))
   (P/('timing'+suffix+'.json')).write_text(json.dumps(summary,indent=2));print('PASS',tag,name,'resident_us',summary[-1]['resident_us'],'device_total_us',summary[-1]['device_including_reset_us'],flush=True)
  del source,q
 guard()
(P/('resources'+suffix+('_profile' if profile else '')+'.json')).write_text(json.dumps(dict(cooperative_launch=True,grid_ctas=9,threads=256,workers=8,tile_pages=4,page_credits=32,active_page_cache_bytes=cache.nbytes,device_pool_live_bytes=cp.get_default_memory_pool().used_bytes(),device_pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),full_backing=full_backing,source_bytes=source.nbytes if 'source' in globals() else (fullsource.nbytes if full_backing else None),scope='resident raw-page backend; GPU query path measured; no physical HBF'),indent=2))
guard()
