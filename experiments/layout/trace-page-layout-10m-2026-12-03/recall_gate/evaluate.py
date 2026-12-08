import os,sys,json,time,hashlib,subprocess,resource
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_recall_gate_20261203");P=Path("/home/kec23008/trace-page-layout-10m-2026-12-03");sys.path.insert(0,str(P));from runner import Engine,summary
os.environ['CUDA_CACHE_DISABLE']='1'
os.environ['TMPDIR']=str(D)
assert (D/'optimization_summary.json').exists();assert not (D/'evaluation.json').exists()
T=time.monotonic();seen=set()
for fn in [P/'train.npy',P/'validation.npy',P/'test.npy',P/'followup/queries.npy',P/'budget_optimizer/eval_queries.npy',Path('/dev/shm/kec23008_cap_ablation_20261203/eval_queries.npy')]:
 for row in np.load(fn,mmap_mode='r'):seen.add(hashlib.sha256(row.tobytes()).digest())
source='/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin';shape=tuple(np.fromfile(source,'u4',count=2));rng=np.random.default_rng(20261217);candidate=rng.choice(shape[0],9000,replace=False);order=np.argsort(candidate);sortedids=candidate[order];sample=np.empty((len(candidate),shape[1]),'f4')
# Sequential source scan avoids thousands of random disk faults.
with open(source,'rb') as f:
 f.seek(8)
 for lo in range(0,shape[0],100000):
  count=min(100000,shape[0]-lo);raw=np.frombuffer(f.read(count*shape[1]*4),'f4').reshape(count,shape[1]);l=np.searchsorted(sortedids,lo);h=np.searchsorted(sortedids,lo+count)
  sample[order[l:h]]=raw[sortedids[l:h]-lo]
qs=[];ids=[]
for i,row in zip(candidate,sample):
 h=hashlib.sha256(row.tobytes()).digest()
 if h in seen:continue
 assert np.isfinite(row).all();seen.add(h);qs.append(row.copy());ids.append(int(i))
 if len(qs)==6144:break
assert len(qs)==6144;q=np.array(qs);np.save(D/'eval_queries.npy',q);np.save(D/'eval_source_rows.npy',ids)
meta=json.loads((P/'inputs.json').read_text());N=meta['N'];DIM=meta['D'];x=np.memmap(meta['base'],'f4',mode='r',shape=(25000000,DIM))[:N]
(D/'eval_manifest.json').write_text(json.dumps(dict(source=source,seed=20261217,calibration=2048,test=4096,query_sha256=hashlib.sha256(q.tobytes()).hexdigest(),disjoint_from_train_and_all_previous_queries=True,layout_frozen_before_query_evaluation=True,query_prepare_seconds=time.monotonic()-T),indent=2))
import faiss
faiss.omp_set_num_threads(4)
def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines();foreign=[r for r in lines if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 with (D/'gpu_guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),foreign=foreign))+'\n')
 return not foreign
usegpu=guard();res=None
if usegpu:
 res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);cfg=faiss.GpuIndexFlatConfig();cfg.device=0;cfg.useFloat16=False
bd=np.full((len(q),10),-np.inf,'f4');bi=np.full((len(q),10),-1,'i8');t=time.monotonic()
for lo in range(0,N,1000000):
 if usegpu:assert guard(),'GPU1 acquired by another job; stop this run';ix=faiss.GpuIndexFlatIP(res,DIM,cfg)
 else:ix=faiss.IndexFlatIP(DIM)
 ix.add(np.array(x[lo:lo+1000000]));ds=[];ii=[]
 for j in range(0,len(q),128):
  a,b=ix.search(q[j:j+128],10);ds.append(a);ii.append(b+lo)
 dd=np.concatenate([bd,np.concatenate(ds)],1);iid=np.concatenate([bi,np.concatenate(ii)],1);ind=np.argsort(-dd,axis=1,kind='stable')[:,:10];bd=np.take_along_axis(dd,ind,1);bi=np.take_along_axis(iid,ind,1);del ix
 print('GT',lo+1000000,time.monotonic()-t,flush=True)
del res
np.savez(D/'eval_gt.npz',ids=bi,scores=bd);gtsecs=time.monotonic()-t
# Independent FP64 audit of both split boundaries.
t=time.monotonic();chosen=[0,2047,2048,6143];aq=q[chosen].astype('f8');ad=np.full((4,10),-np.inf);ai=np.full((4,10),-1,'i8')
for lo in range(0,N,100000):
 scores=aq@np.asarray(x[lo:lo+100000]).astype('f8').T;pick=np.argpartition(-scores,9,axis=1)[:,:10];dd=np.concatenate([ad,np.take_along_axis(scores,pick,1)],1);ii=np.concatenate([ai,pick+lo],1);ind=np.argsort(-dd,axis=1,kind='stable')[:,:10];ad=np.take_along_axis(dd,ind,1);ai=np.take_along_axis(ii,ind,1)
overlap=[len(set(a)&set(b)) for a,b in zip(ai,bi[chosen])];assert overlap==[10]*4
(D/'eval_gt_audit.json').write_text(json.dumps(dict(queries=chosen,FP64_top10_overlap=overlap,seconds=time.monotonic()-t,gt_seconds=gtsecs,gt_backend='GPU1 FP32 exhaustive' if usegpu else 'CPU FP32 exhaustive'),indent=2))
g=np.memmap(meta['graph'],'u4',mode='r',shape=(N,64));e=Engine(x,g);rows=[];selected={};searcht=time.monotonic()
for name,path in [('graph_bnp',P/'layout_graph_bnp.npz'),('train_paths',P/'layout_train_paths.npz'),('exact_old',Path('/dev/shm/kec23008_cap_ablation_20261203/layout_old.npz')),('exact_reserved',Path('/dev/shm/kec23008_cap_ablation_20261203/layout_reserved.npz')),('old',D/'layout_old.npz'),('reserved',D/'layout_reserved.npz')]:
 z=np.load(path);layout=(z['perm'],z['inv'],3)
 for split,start,end in [('cal',0,2048),('test',2048,6144)]:
  for L in [48,64,80,96,112,128,160,192]:
   a,s,_,secs=e.run(q[start:end],layout,L=L,width=16,threads=4);np.savez(D/f'eval_{split}_{name}_L{L}.npz',answers=a,stats=s);r=dict(layout=name,split=split,L=L,**summary(a,s,bi[start:end],secs));rows.append(r);print(json.dumps(r),flush=True)
  if split=='cal':
   ok=[r for r in rows if r['layout']==name and r['split']=='cal' and r['recall']>=.95];selected[name]=min(ok,key=lambda r:r['pages'])['L'] if ok else None;(D/'eval_selection.json').write_text(json.dumps(selected,indent=2))
(D/'evaluation.json').write_text(json.dumps(dict(rows=rows,selected=selected,width=16,search_seconds=time.monotonic()-searcht,total_seconds=time.monotonic()-T,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,GT_audit_pass=True,physical_HBF_measured=False),indent=2))
