"""Prepared official32M IVF-PQ control. Remote-only; one configuration/process.
No automatic independent-test tuning. CPU-fed endpoint, not HBF performance.
"""
import argparse,os,socket,json,struct,time,hashlib,subprocess,threading,gc
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','inspect','calibrate'])
p.add_argument('--out',required=True);p.add_argument('--index-dir',required=True);p.add_argument('--base',required=True);p.add_argument('--queries',required=True)
p.add_argument('--dataset-manifest',required=True);p.add_argument('--gt');p.add_argument('--gt-manifest');p.add_argument('--gpu',type=int,default=1);p.add_argument('--authorized-gpu-window',action='store_true')
p.add_argument('--seed',type=int,default=417);p.add_argument('--pq',type=int,default=32);p.add_argument('--nlist',type=int,default=16384);p.add_argument('--train-rows',type=int,default=2097152);p.add_argument('--extend-rows',type=int,default=131072)
p.add_argument('--nprobe',type=int,default=128);p.add_argument('--R',type=int,default=2048);p.add_argument('--internal-batch',type=int,default=32);p.add_argument('--rep',type=int,default=3)
p.add_argument('--diagnostic',action='store_true')
p.add_argument('--verify-labels')
p.add_argument('--candidate-metric',choices=['sqeuclidean','inner_product'],default='sqeuclidean')
p.add_argument('--rerank-chunk',type=int,choices=[64,128,256],default=256)
p.add_argument('--sort-query-chunk',type=int,choices=[16,32,64,128],default=128)
a=p.parse_args();assert socket.gethostname().split('.')[0]=='cloudsys01' and a.authorized_gpu_window
assert a.phase!='calibrate' or (a.gt and a.gt_manifest)
r=Path(a.out);r.mkdir(parents=True,exist_ok=False);ix=Path(a.index_dir)
source_bytes=Path(__file__).read_bytes();(r/'runner.py').write_bytes(source_bytes)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def guard():
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[z for z in rows if z.split(',')[0].strip()==uuid and int(z.split(',')[1])!=os.getpid()]
 assert not foreign,('Foreign context',foreign)
t=time.monotonic()
while time.monotonic()-t<60:guard();time.sleep(2)
os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
def watch():
 while True:
  time.sleep(2)
  try:guard()
  except Exception as e:(r/'interrupted.json').write_text(json.dumps({'reason':str(e)}));os._exit(72)
threading.Thread(target=watch,daemon=True).start()
import numpy as np,cupy as cp,rmm,cuvs
from cuvs.neighbors import ivf_pq
from cuvs.common import Resources
from rmm.allocators.cupy import rmm_cupy_allocator
cap=(44<<30) if a.phase=='build' else (1984<<20)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),cap));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
cp.cuda.runtime.free(0);free0,total=cp.cuda.runtime.memGetInfo()
def stat():
 c=mr.allocation_counts;physical=total-cp.cuda.runtime.memGetInfo()[0];assert physical-(total-free0)<=((44<<30) if a.phase=='build' else (2<<30)),'Observed physical algorithm allocation exceeds budget'
 return dict(current=int(c.current_bytes),peak=int(c.peak_bytes),physical_used=physical,context_baseline=total-free0,limit=cap)
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 assert Path(path).stat().st_size==8+n*d*4
 return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))
raw=fbin(a.base);assert raw.shape==(32000000,512)
dm=json.loads(Path(a.dataset_manifest).read_text());assert dm['complete'] and dm['rows']==32000000 and dm['dim']==512 and Path(dm['base']).resolve()==Path(a.base).resolve()
assert dm['query_sha256']==sha(a.queries)
config=dict(params=vars(a),version=cuvs.__version__,source_sha256=hashlib.sha256(source_bytes).hexdigest(),base_path=str(Path(a.base).resolve()),base_shape=list(raw.shape),base_bytes=Path(a.base).stat().st_size,base_sha256=dm['base_sha256'],dataset_manifest_sha256=sha(a.dataset_manifest),scope='actual CPU-backed endpoint; not HBF')
(r/'config.json').write_text(json.dumps(config,indent=2))
try:
 if a.phase=='build':
  assert not (ix/'index.bin').exists();ix.mkdir(parents=True,exist_ok=True)
  # Deterministic corpus-only sample; no query or test information used.
  assert a.train_rows>=64*a.nlist and a.train_rows<=len(raw),'Insufficient distinct corpus training samples'
  positions=np.random.default_rng(a.seed).choice(len(raw),size=a.train_rows,replace=False).astype(np.int64)
  np.save(ix/'training_positions.npy',positions)
  sample_host=np.asarray(raw[positions],dtype='f4');sample=cp.asarray(sample_host);cp.cuda.get_current_stream().synchronize()
  for start in range(0,len(sample_host),65536):
   assert np.array_equal(sample[start:start+65536].get(),sample_host[start:start+65536]),'Full sampled training transfer mismatch'
  del sample_host
  ip=ivf_pq.IndexParams(n_lists=a.nlist,metric=a.candidate_metric,pq_bits=8,pq_dim=a.pq,kmeans_n_iters=25,kmeans_trainset_fraction=1.0,add_data_on_build=False,conservative_memory_allocation=True,max_train_points_per_pq_code=256,codes_layout='interleaved')
  idx=ivf_pq.build(ip,sample);cp.cuda.runtime.deviceSynchronize();del sample;gc.collect();stat()
  for lo in range(0,len(raw),a.extend_rows):
   hi=min(lo+a.extend_rows,len(raw));chunk=cp.asarray(np.asarray(raw[lo:hi]));ids=cp.arange(lo,hi,dtype=cp.int64);cp.cuda.get_current_stream().synchronize()
   ivf_pq.extend(idx,chunk,ids);cp.cuda.runtime.deviceSynchronize();del chunk,ids;gc.collect();stat()
   with (r/'extend.jsonl').open('a') as f:f.write(json.dumps({'through':hi,'memory':stat()})+'\n')
  ivf_pq.save(str(ix/'index.bin'),idx);cp.cuda.runtime.deviceSynchronize()
  # Checkpoint exists even if later metadata validation fails; no complete manifest until gates pass.
  assert len(idx)==len(raw)
  report=dict(complete=True,rows=len(idx),pq=a.pq,nlist=a.nlist,metric=a.candidate_metric,final_metric='raw_squared_l2',build=stat(),training_rows=a.train_rows,training_seed=a.seed,full_training_sample_transfer_exact=True,training_positions_sha256=sha(ix/'training_positions.npy'),index_sha256=sha(ix/'index.bin'),base=config['base_path'],base_sha256=config['base_sha256'],source_sha256=config['source_sha256'])
  (ix/'build.json').write_text(json.dumps(report,indent=2));(r/'result.json').write_text(json.dumps(report,indent=2))
 elif a.phase=='inspect':
  build=json.loads((ix/'build.json').read_text());assert build['complete'] and build['rows']==len(raw) and build['pq']==a.pq and build['nlist']==a.nlist and build['base_sha256']==dm['base_sha256']
  assert build['metric']==a.candidate_metric and sha(ix/'index.bin')==build['index_sha256']
  idx=ivf_pq.load(str(ix/'index.bin'));cp.cuda.runtime.deviceSynchronize()
  assert len(idx)==len(raw) and idx.n_lists==a.nlist and idx.pq_dim==a.pq and idx.pq_bits==8 and idx.dim==512
  (r/'inspection.json').write_text(json.dumps(dict(complete=True,index_sha256=build['index_sha256'],rows=len(idx),memory=stat(),source_sha256=config['source_sha256'],scope='independent2GiB load/identity gate; no search quality eligibility'),indent=2))
 else:
  build=json.loads((ix/'build.json').read_text());assert build['complete'] and build['rows']==len(raw) and build['pq']==a.pq and build['nlist']==a.nlist and build['base']==config['base_path'] and build['base_sha256']==dm['base_sha256']
  assert build['metric']==a.candidate_metric and sha(ix/'index.bin')==build['index_sha256'];gm=json.loads(Path(a.gt_manifest).read_text());assert gm.get('complete') is True,'GT completion proof required'
  # GT artifact identity/scope must be explicitly frozen by coordinator.
  assert gm.get('strict_id_gt') is True and gm.get('identity',{}).get('N')==32000000 and gm['identity'].get('D')==512 and gm.get('strict_gt_ids_sha256')==sha(a.gt),'GT manifest contract mismatch'
  assert gm['identity'].get('query_sha256')==sha(a.queries) and gm['identity'].get('base_sha256')==dm['base_sha256'],'Dataset/query identity mismatch'
  assert gm['identity'].get('query_rows')==[0,8704] and gm['identity'].get('split')==dict(training=[0,4096],calibration=[4096,4608],test=[4608,8704]),'GT query-split mismatch'
  gt=np.load(a.gt,mmap_mode='r');assert gt.shape[0]>=8704 and gt.shape[1]>=10
  queries=fbin(a.queries);idx=ivf_pq.load(str(ix/'index.bin'));cp.cuda.runtime.deviceSynchronize();assert len(idx)==len(raw);stat()
  if a.verify_labels:
   inferred=np.load(a.verify_labels);target_ids=inferred['ids'];labels=inferred['labels'];assert target_ids.shape==labels.shape and ((labels>=0)&(labels<a.nlist)).all()
   assert np.array_equal(inferred['query_ids'],np.arange(4096,4128)) and np.array_equal(target_ids,gt[4096:4128,:10])
   sizes_owner=idx.list_sizes;sizes=sizes_owner.copy_to_host();cp.cuda.runtime.deviceSynchronize();matched=np.zeros(labels.shape,dtype=bool)
   for label in np.unique(labels):
    member_owner=idx.list_indices(int(label),n_rows=int(sizes[label]));members=member_owner.copy_to_host();cp.cuda.runtime.deviceSynchronize()
    selected=labels==label;matched[selected]=np.isin(target_ids[selected],members)
   np.save(r/'verified_gt_label_membership.npy',matched)
   (r/'stored_label_audit.json').write_text(json.dumps(dict(total=int(matched.size),matched=int(matched.sum()),all_match=bool(matched.all()),labels_sha256=sha(a.verify_labels),source='official list_indices.copy_to_host; no CAI stride conversion'),indent=2))
  # Reused bounded pinned input/staging; exact raw vectors remain pageable CPU backing.
  B=128;C=a.rerank_chunk;holders=[]
  def pin(shape,dtype):
   mem=cp.cuda.alloc_pinned_memory(int(np.prod(shape))*np.dtype(dtype).itemsize);holders.append(mem);return np.frombuffer(mem,dtype=dtype,count=int(np.prod(shape))).reshape(shape)
  hq=pin((B,512),'f4');hv=pin((B,C,512),'f4');q=cp.empty((B,512),'f4');x=cp.empty((B,C,512),'f4');scores=cp.empty((B,a.R),'f4')
  kernel=cp.RawKernel(r'''extern "C" __global__ void score(const float*x,const float*q,float*out,int b,int c,int R,int start){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=b*c)return;int qi=w/c,j=w%c;float s=0;for(int d=l;d<512;d+=32){float z=x[(long long)w*512+d]-q[qi*512+d];s=fmaf(z,z,s);}for(int z=16;z;z/=2)s+=__shfl_down_sync(0xffffffff,s,z);if(l==0)out[qi*R+start+j]=s;}''','score')
  resources=Resources();sp=ivf_pq.SearchParams(n_probes=a.nprobe,lut_dtype=np.float32,internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=a.internal_batch)
  # Centroid accessor is audited separately: a prior temporary-view D2H failed.
  # Candidate/score diagnostics must not depend on that accessor.
  rows=[]
  copy_done=cp.cuda.Event();copy_pending=False
  for rep in range(-1,a.rep):
   answers=[];timeline=[];tall=time.perf_counter_ns()
   for start in range(4096,4608,B):
    t0=time.perf_counter_ns();cp.cuda.nvtx.RangePush('query_H2D');hq[:]=queries[start:start+B];q.set(hq);cp.cuda.get_current_stream().synchronize();cp.cuda.nvtx.RangePop();ts=time.perf_counter_ns()
    cp.cuda.nvtx.RangePush('navigation_search');dd,ii=ivf_pq.search(sp,idx,q,a.R,resources=resources);resources.sync();cp.cuda.nvtx.RangePop();te=time.perf_counter_ns()
    cp.cuda.nvtx.RangePush('candidate_D2H');ids=cp.asarray(ii).get();dist=cp.asarray(dd).get();cp.cuda.nvtx.RangePop()
    assert ids.dtype==np.dtype('int64') and dist.dtype==np.dtype('float32')
    assert np.isfinite(dist).all() and ((ids>=0)&(ids<len(raw))).all(),'Invalid candidate: preserve failure; do not silently clip'
    assert all(len(np.unique(z))==a.R for z in ids)
    del dd,ii  # Search buffers are no longer needed after synchronized D2H.
    for lo in range(0,a.R,C):
     hi=min(lo+C,a.R);assert hi-lo==C,'R must be multiple256'
     # Host may refill pinned staging only after its prior DMA completed.
     # Event precedes score: this preserves CPU refill / GPU score overlap.
     cp.cuda.nvtx.RangePush('pinned_reuse_wait')
     if copy_pending:copy_done.synchronize()
     cp.cuda.nvtx.RangePop();cp.cuda.nvtx.RangePush('CPU_raw_gather')
     np.take(raw,ids[:,lo:hi].ravel(),axis=0,out=hv.reshape(-1,512),mode='clip');cp.cuda.nvtx.RangePop();cp.cuda.nvtx.RangePush('raw_H2D');x.set(hv)
     copy_done.record();copy_pending=True
     cp.cuda.nvtx.RangePop();cp.cuda.nvtx.RangePush('exact_distance');kernel(((B*C+7)//8,),(256,),(x,q,scores,B,C,a.R,lo));cp.cuda.nvtx.RangePop()
    host_ids32=ids.astype(np.uint32);dids=cp.asarray(host_ids32);assert bool(cp.all(cp.isfinite(scores)&(scores>=0)).get()),'Invalid exact score'
    cp.cuda.nvtx.RangePush('exact_topk');selected=cp.empty((B,10),dtype=cp.uint32)
    for qlo in range(0,B,a.sort_query_chunk):
     qhi=min(B,qlo+a.sort_query_chunk);part=scores[qlo:qhi];bits=cp.where(part==0,cp.uint32(0),part.view(cp.uint32));keys=(bits.astype(cp.uint64)<<cp.uint64(32))|dids[qlo:qhi].astype(cp.uint64);del bits
     order=cp.argsort(keys,axis=1)[:,:10];selected[qlo:qhi]=cp.take_along_axis(dids[qlo:qhi],order,axis=1);del keys,order
    cp.cuda.nvtx.RangePop();cp.cuda.nvtx.RangePush('result_D2H');ans=selected.get();cp.cuda.get_current_stream().synchronize();cp.cuda.nvtx.RangePop()
    if a.diagnostic:
     actual_scores=scores.get();np.savez(r/f'candidates-rep{rep}-q{start}.npz',ids=ids,approx=dist,exact=actual_scores,answer=ans)
     maxerror=0.0
     for qi in range(B):
      delta=np.asarray(raw[ids[qi]],dtype='f4')-np.asarray(queries[start+qi],dtype='f4')
      reference=np.sum(delta*delta,axis=1,dtype='f4');maxerror=max(maxerror,float(np.max(np.abs(reference-actual_scores[qi]))))
      assert np.allclose(actual_scores[qi],reference,rtol=3e-6,atol=1e-5),'CPU candidate score diagnostic failed'
      expected=ids[qi][np.lexsort((ids[qi],actual_scores[qi]))[:10]];assert np.array_equal(expected,ans[qi])
     coverage=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ids,gt[start:start+B,:10])]))
     (r/f'diagnostic-rep{rep}-q{start}.json').write_text(json.dumps(dict(candidate_gt_coverage=coverage,max_cpu_score_error=maxerror,full_cpu_topk_equal=True)))
    answers.append(ans);timeline.append(dict(query=start,endpoint_ns=time.perf_counter_ns()-t0,search_dispatch_sync_ns=te-ts));stat();del dids,selected
   wall=time.perf_counter_ns()-tall
   output=np.concatenate(answers);np.save(r/f'ids-rep{rep}.npy',output)
   recall=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(output,gt[4096:4608,:10])]))
   row=dict(rep=rep,recall=recall,wall_ns=wall,memory=stat(),batches=timeline);rows.append(row);(r/'progress.json').write_text(json.dumps(rows,indent=2))
  result=dict(complete=True,eligible=all(z['recall']>=.965 for z in rows if z['rep']>=0),repetitions=rows,pinned_bytes=hq.nbytes+hv.nbytes,queries=[4096,4608],limitations=['Custom exact rerank and packed-key CuPy argsort must be shared with graph controls before matched endpoint claims','Search dispatch-to-sync is not pure GPU compute','RMM cap and physical snapshots do not prove all transient non-RMM allocations','No GPU/raw page cache in this initial official system control'])
  (r/'result.json').write_text(json.dumps(result,indent=2))
except Exception as e:(r/'failure.json').write_text(json.dumps(dict(type=type(e).__name__,error=str(e)),indent=2));raise
