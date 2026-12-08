"""Official resident IVF search with common graph raw-provider/refinement.
Only exact selector query-row grouping changes to bound large-R workspace.
Launch through guard_command on an authorized remote GPU; no implicit test tuning.
"""
import argparse,hashlib,json,os,socket,struct,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','calibrate','test','profile']);p.add_argument('--out',required=True);p.add_argument('--index-dir',required=True);p.add_argument('--nprobe',type=int,required=True);p.add_argument('--R',type=int,required=True);p.add_argument('--internal-batch',type=int,default=8);p.add_argument('--raw-mib',type=int,default=0);p.add_argument('--raw-ranking');p.add_argument('--raw-training-manifest');p.add_argument('--qualification',required=True);p.add_argument('--reps',type=int,default=3);p.add_argument('--feed',choices=['vector','page'],default='vector');p.add_argument('--chunk',type=int,choices=[64,128,256],default=256);a=p.parse_args();a.profile=a.mode=='profile'
assert socket.gethostname().split('.')[0]=='cloudsys01' and os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1')
assert a.R>=10 and a.R%256==0 and a.raw_mib>=0
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');out=Path(a.out);out.mkdir(exist_ok=False);ix=Path(a.index_dir)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
source_path=Path(__file__);provider_path=source_path.with_name('ivf_shared_refine.py');provider=provider_path.read_text();provider_sha=sha(provider_path)
# Preserve the common gather/distance provider exactly; partition only independent
# query rows of its exact selector to bound workspace for large official IVF R.
selection_source=' dids=cp.asarray(hostids) if device_ids is None else device_ids;keys=ordered_keys(scores,dids);order=cp.argsort(keys,axis=1)[:,:10];danswer=cp.take_along_axis(dids,order,axis=1)'
selection_bounded=''' dids=cp.asarray(hostids) if device_ids is None else device_ids;danswer=cp.empty((B,10),dtype=cp.uint32)
 for qlo in range(0,B,16):
  qhi=min(B,qlo+16);keys=ordered_keys(scores[qlo:qhi],dids[qlo:qhi]);order=cp.argsort(keys,axis=1)[:,:10];danswer[qlo:qhi]=cp.take_along_axis(dids[qlo:qhi],order,axis=1);del keys,order'''
assert provider.count(selection_source)==1
provider=provider.replace(selection_source,selection_bounded)
(out/'source.py').write_bytes(source_path.read_bytes());(out/'ivf_shared_refine.py').write_text(provider)
source=json.loads((root/'dataset32m_manifest.json').read_text());build=json.loads((ix/'build.json').read_text());assert source['complete'] and build['complete'] and build['rows']==source['rows']==32000000 and build['base_sha256']==source['base_sha256'];assert build['metric']=='inner_product';assert sha(ix/'index.bin')==build['index_sha256']
assert sha(source['query_path'])==source['query_sha256']=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
gm=json.loads((root/'gt32m_cuvs/gt_manifest.json').read_text());assert gm['complete'] and gm['identity']['base_sha256']==source['base_sha256'] and gm['identity']['query_sha256']==source['query_sha256'];assert sha(root/'gt32m_cuvs/strict_gt_ids_8704.npy')==gm['strict_gt_ids_sha256']=='06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'
assert gm['identity']['N']==32000000 and gm['identity']['D']==512 and gm['identity']['split']==dict(training=[0,4096],calibration=[4096,4608],test=[4608,8704])
qualified=json.loads(Path(a.qualification).read_text());assert qualified['complete'] and qualified['eligible']
quality=qualified.get('quality',qualified.get('repetitions',[]));measured_quality=[x for x in quality if x.get('rep',0)>=0];assert len(measured_quality)>=3 and all(x['recall']>=.965 for x in measured_quality)
config=dict(index_sha256=build['index_sha256'],candidate_metric='inner_product',final_metric='raw_squared_l2',nprobe=a.nprobe,R=a.R,internal_batch=a.internal_batch,B=128,chunk=a.chunk,sort_query_chunk=16,feed=a.feed,raw_mib=a.raw_mib,provider_sha256=provider_sha,effective_provider_sha256=hashlib.sha256(provider.encode()).hexdigest(),endpoint_sha256=sha(source_path))
freeze_paths=[source_path,provider_path,ix/'index.bin',Path(source['base_path']),Path(source['query_path'])]
if a.raw_ranking:freeze_paths.append(Path(a.raw_ranking))
file_stats={str(x):(x.stat().st_size,x.stat().st_mtime_ns) for x in freeze_paths}
identity=dict(dataset_manifest_sha256=sha(root/'dataset32m_manifest.json'),base_sha256=source['base_sha256'],query_sha256=source['query_sha256'],index_sha256=build['index_sha256'])
if a.mode in ('test','profile'):assert qualified['identity']==identity and qualified['queries']==[4096,4608]
if a.mode=='train':
 # Quality-screen runner stores its parameter snapshot in config.json, independently hashed below.
 qconfig_path=Path(a.qualification).with_name('config.json');qscreen=json.loads(qconfig_path.read_text());qconfig=qscreen['params']
 assert qualified['queries']==[4096,4608] and qconfig['phase']=='calibrate'
 assert qconfig['nprobe']==a.nprobe and qconfig['R']==a.R and qconfig['internal_batch']==a.internal_batch and qconfig['candidate_metric']=='inner_product'
 assert qscreen['base_sha256']==source['base_sha256'] and qscreen['dataset_manifest_sha256']==identity['dataset_manifest_sha256']
 assert Path(qconfig['index_dir']).resolve()==ix.resolve() and qconfig['pq']==build['pq'] and qconfig['nlist']==build['nlist']
 assert Path(qconfig['queries']).resolve()==Path(source['query_path']).resolve()
 assert Path(qconfig['gt']).resolve()==(root/'gt32m_cuvs/strict_gt_ids_8704.npy').resolve()
 assert sha(Path(a.qualification).with_name('runner.py'))==qscreen['source_sha256']
 config['quality_screen_config_sha256']=sha(qconfig_path)
import numpy as np,cupy as cp,rmm
from cuvs.neighbors import ivf_pq
from cuvs.common import Resources
from rmm.allocators.cupy import rmm_cupy_allocator
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),1984<<20));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
cp.cuda.runtime.free(0);initial_free,total=cp.cuda.runtime.memGetInfo();context_baseline=total-initial_free;pinned_bytes=0
idx=ivf_pq.load(str(ix/'index.bin'));cp.cuda.runtime.deviceSynchronize();assert len(idx)==32000000
resources=Resources();search_params=ivf_pq.SearchParams(n_probes=a.nprobe,lut_dtype=np.float32,internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=a.internal_batch)
def stats():
 c=mr.allocation_counts;physical=total-cp.cuda.runtime.memGetInfo()[0];assert c.peak_bytes<=1984<<20 and pinned_bytes<=16<<30 and physical-context_baseline<=2<<30
 return dict(shared_device_current=int(c.current_bytes),shared_device_peak=int(c.peak_bytes),shared_pinned_host_current=pinned_bytes,physical_sample_delta_from_initial_context=physical-context_baseline)
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 assert d==512;return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
N=32000000;B=128;block=a.chunk;raw=fbin(source['base_path']);queries=fbin(source['query_path']);pages=raw.reshape(N//2,1024);q=cp.empty((B,512),'f4')
qpin=cp.cuda.alloc_pinned_memory(B*512*4);pinned_bytes+=B*512*4;hq=np.frombuffer(qpin,dtype='f4').reshape(B,512)
def search(start):
 hq[:]=queries[start:start+B];q.set(hq);cp.cuda.get_current_stream().synchronize()
 if a.profile:cp.cuda.nvtx.RangePush('navigation_official_ivf')
 dd,ii=ivf_pq.search(search_params,idx,q,a.R,resources=resources);resources.sync()
 if a.profile:cp.cuda.nvtx.RangePop();cp.cuda.nvtx.RangePush('candidate_D2H')
 native=cp.asarray(ii);approx=cp.asarray(dd);host_native=native.get();host_approx=approx.get()
 assert host_native.dtype==np.int64 and np.isfinite(host_approx).all() and ((host_native>=0)&(host_native<N)).all()
 chosen_gpu=native.astype(cp.uint32);chosen=host_native.astype(np.uint32);cp.cuda.get_current_stream().synchronize()
 if a.profile:cp.cuda.nvtx.RangePop()
 return chosen,chosen_gpu,host_approx
result=dict(complete=False,configuration=config,identity=identity,records=[],qualification_sha256=sha(a.qualification),scope='Official IP candidate generation, original exact L2 final metric; common graph gather/distance provider, exact packed-key selector grouped by16 query rows for workspace. Candidate chunk is explicitly frozen and may differ from graph. Event spans are not active GPU union. No HBF E2E inference.')
try:
 if a.mode=='train':
  counts=np.zeros(N//2,dtype=np.uint64);files=[]
  for start in range(0,4096,B):
   chosen,device_chosen,approx=search(start);assert all(len(np.unique(row))==a.R for row in chosen)
   # Same ordinary demand-frequency definition: each valid selected vector demands its4KiB raw page.
   page_ids,frequency=np.unique(chosen.astype(np.int64).ravel()//2,return_counts=True);counts[page_ids]+=frequency.astype(np.uint64)
   path=out/f'terminal-{start}.npy';np.save(path,chosen);files.append(dict(path=str(path),sha256=sha(path),query_offset=start,query_count=B));stats();del device_chosen
  order=np.lexsort((np.arange(len(counts),dtype=np.uint32),-counts.astype(np.int64))).astype('<u4');order.tofile(out/'raw_frequency.u32');np.save(out/'raw_counts.npy',counts)
  result.update(complete=True,queries=[0,4096],files=files,raw_ranking_sha256=sha(out/'raw_frequency.u32'),raw_ranking_path=str(out/'raw_frequency.u32'),memory=stats(),training_only=True)
 else:
  assert a.raw_ranking and a.raw_training_manifest
  tm=json.loads(Path(a.raw_training_manifest).read_text());assert tm['complete'] and tm['training_only'] and tm['queries']==[0,4096] and tm['identity']==identity
  assert tm['configuration']['nprobe']==a.nprobe and tm['configuration']['R']==a.R and tm['configuration']['internal_batch']==a.internal_batch
  config['quality_screen_config_sha256']=tm['configuration']['quality_screen_config_sha256']
  assert sha(a.raw_ranking)==tm['raw_ranking_sha256']
  cache_count=a.raw_mib*1024**2//4096;ranking=np.fromfile(a.raw_ranking,dtype='<u4');assert len(ranking)==N//2
  cache_pages=np.sort(ranking[:cache_count].astype(np.int64));assert len(cache_pages)==cache_count and np.all(cache_pages[1:]>cache_pages[:-1]) and np.all(cache_pages<N//2)
  config['raw_ranking_sha256']=sha(a.raw_ranking)
  if a.mode in ('test','profile'):assert qualified['configuration']==config
  cache=cp.empty((cache_count,1024),'f4');staging=cp.empty((B*block*2,512),'f4');scores=cp.empty((B,a.R),'f4');mapping=cp.empty((B*block,),'i4')
  pin=cp.cuda.alloc_pinned_memory(B*block*1024*4);pinned_bytes+=B*block*1024*4;hv=np.frombuffer(pin,dtype='f4').reshape(B*block*2,512)
  for start in range(0,cache_count,B*block):
   count=min(B*block,cache_count-start);np.take(pages,cache_pages[start:start+count],axis=0,out=hv.reshape(-1,1024)[:count]);cache[start:start+count].set(hv.reshape(-1,1024)[:count]);cp.cuda.get_current_stream().synchronize()
  exec(compile(provider,str(provider_path),'exec'),globals())
  start_query=4096 if a.mode=='calibrate' else 4608;end_query=4608 if a.mode=='calibrate' else 4736 if a.mode=='profile' else 8704
  answers=[]
  for rep in range(-1,a.reps):
   batchanswers=[]
   if a.mode=='profile' and rep==0:cp.cuda.nvtx.RangePush('capture_region')
   for start in (range(4096,4224,B) if rep==-1 else range(start_query,end_query,B)):
    t=time.perf_counter_ns();chosen,dchosen,approx=search(start);answer,traffic=refine(chosen,validate=False,device_ids=dchosen);wall=time.perf_counter_ns()-t
    assert all(len(np.unique(row))==a.R for row in chosen) and (answer<N).all() and all(len(np.unique(row))==10 for row in answer)
    if rep==-1:
     gs=scores.get()
     for qi in range(B):
      delta=np.asarray(raw[chosen[qi]],dtype='f4')-hq[qi];reference=np.sum(delta*delta,axis=1,dtype='f4');assert np.allclose(gs[qi],reference,rtol=3e-6,atol=1e-5)
      assert np.array_equal(answer[qi],chosen[qi][np.lexsort((chosen[qi],gs[qi]))[:10]])
     if cache_count:
      del dchosen;dchosen=None  # Fixture replaces the warmup IDs, not an additional live batch.
      cached=int(cache_pages[0])*2;cached_set=set(cache_pages.tolist());cold=next(x for x in range(N//2) if x not in cached_set)*2
      other=np.setdiff1d(np.arange(a.R+2,dtype=np.uint32),[cached,cold])[:a.R-2];row=np.concatenate(([cached,cold],other)).astype(np.uint32);fixture=np.tile(row,(B,1));fixture[:,-2:]=np.iinfo(np.uint32).max
      _,fixture_traffic=refine(fixture,validate=True);assert fixture_traffic['cache_hit_requests']>0 and fixture_traffic['staged_h2d_bytes']>0 and fixture_traffic['padding_slots']==2*B
      result['provider_fixture']=fixture_traffic
    else:
     batchanswers.append(answer);result['records'].append(dict(rep=rep,query=start,service_wall_ns=wall,traffic=traffic,memory=stats()));np.savez(out/f'candidates-r{rep}-q{start}.npz',ids=chosen,answer=answer,raw_approx=approx)
    del dchosen
   if rep>=0:answers.append(np.concatenate(batchanswers))
   if a.mode=='profile' and rep==0:cp.cuda.nvtx.RangePop()
  gt=np.load(root/'gt32m_cuvs/strict_gt_ids_8704.npy',mmap_mode='r')[start_query:end_query,:10];quality=[]
  for rep,answer in enumerate(answers):
   values=np.array([len(set(x)&set(y))/10 for x,y in zip(answer,gt)]);quality.append(dict(rep=rep,recall=float(values.mean())))
  result.update(complete=True,queries=[start_query,end_query],quality=quality,eligible=all(x['recall']>=(.965 if a.mode=='calibrate' else .96) for x in quality),memory=stats(),raw_training_manifest_sha256=sha(a.raw_training_manifest));np.save(out/'answers.npy',np.array(answers))
  if a.profile:result['data_ready_refine_event_intervals_ms']=[cp.cuda.get_elapsed_time(x,y) for x,y in profile_events];result['data_ready_topk_event_intervals_ms']=[cp.cuda.get_elapsed_time(x,y) for x,y in topk_events]
 assert all((Path(path).stat().st_size,Path(path).stat().st_mtime_ns)==value for path,value in file_stats.items()),'Input or code changed during run'
 assert sha(source_path)==config['endpoint_sha256'] and sha(provider_path)==provider_sha
except Exception as e:result['complete']=False;result['error']=repr(e);raise
finally:(out/'summary.json').write_text(json.dumps(result,indent=2))
