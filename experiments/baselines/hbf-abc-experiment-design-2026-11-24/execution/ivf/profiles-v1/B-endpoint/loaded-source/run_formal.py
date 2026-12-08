import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,json,gzip,hashlib,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--kind',choices=['A','B','C','C-fixed'],required=True);p.add_argument('--mode',choices=['FUNCTIONAL','L3','P3'],default='FUNCTIONAL');p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=512);p.add_argument('--repeats',type=int,default=1);p.add_argument('--nprobe',type=int,default=1408);p.add_argument('--r',type=int,default=2048);p.add_argument('--parent-probes',type=int,default=64);p.add_argument('--child-probes',type=int,default=64);p.add_argument('--initial',type=int,default=512);p.add_argument('--step',type=int,default=448);p.add_argument('--min-probes',type=int,default=1408);p.add_argument('--max-probes',type=int,default=2048);p.add_argument('--stable',type=int,default=2);p.add_argument('--trace-first',action='store_true');p.add_argument('--gt',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
import cupy as cp
cp.get_default_memory_pool().set_limit(size=8*1024**3-128*1024**2)
from engine_formal import Search,fbin
queries=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load(a.gt,mmap_mode='r');assert a.start+a.count<=len(gt);assert a.count%32==0
s=Search(a.export,'/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin',a.mode);config=vars(a).copy();config={k:str(v) if isinstance(v,Path) else v for k,v in config.items()};config['query_slice_sha256']=hashlib.sha256(np.asarray(queries[a.start:a.start+a.count]).tobytes()).hexdigest();config['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')};
def filehash(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return dict(path=str(path),size=Path(path).stat().st_size,sha256=h.hexdigest())
manifest=json.loads((a.export/'manifest.json').read_text())
config['artifact_hashes']=[filehash(x) for x in [Path(__file__).with_name('ivf_kernels.cu'),Path(__file__).resolve().parents[1]/'model'/'hbf_model.py',a.export/'manifest.json',a.export/'payload.bin',a.export/'directory.npy',a.export/'centers.npy',a.export/'books.npy',a.export/'parent_centers.npy',a.export/'leaf_parent.npy',Path(manifest['source_index']),a.gt]]
import shutil
source_dir=a.out/'loaded-source';source_dir.mkdir()
for name in ('run_formal.py','engine_formal.py','reference.py','ivf_kernels.cu'):
 shutil.copy2(Path(__file__).with_name(name),source_dir/name)
shutil.copy2(Path(__file__).resolve().parents[1]/'model'/'hbf_model.py',source_dir/'hbf_model.py')
config['source_snapshot']=str(source_dir)
config['cold_policy']='At repetition start; model bank buffers and real GPU payload caches persist across ready32 windows within repetition.'
(a.out/'config.json').write_text(json.dumps(config,indent=2));rows=[]
# Warm only tune queries and then destroy all data-cache/model state.
saved_profile=os.environ.pop('ANN_CUDA_PROFILE',None);saved_mode=s.mode;s.mode='FUNCTIONAL';s.begin_rep()
wa,wd,wc,warm=s.search(np.ascontiguousarray(queries[:32]),a.kind,nprobe=a.nprobe,R=a.r,parent_probes=a.parent_probes,child_probes=a.child_probes,initial=a.initial,step=a.step,min_probes=a.min_probes,max_probes=a.max_probes,stable=a.stable)
(a.out/'warmup.json').write_text(json.dumps(dict(queries='0:32 tune only',scope='FUNCTIONAL initialization only; no HBF model, profiling disabled. Data caches and bank state cleared before every measured rep.',metrics=warm),indent=2));del wa,wd,wc
s.mode=saved_mode;s.profiled=False
if saved_profile is not None:os.environ['ANN_CUDA_PROFILE']=saved_profile
for rep in range(a.repeats):
 s.begin_rep()
 for lo in range(a.start,a.start+a.count,32):
  trace=gzip.open(a.out/f'trace_r{rep}_q{lo}.jsonl.gz','wt',compresslevel=1) if a.trace_first and rep==0 and lo==a.start else None;s.trace=trace
  try:ans,dist,cand,row=s.search(np.ascontiguousarray(queries[lo:lo+32]),a.kind,nprobe=a.nprobe,R=a.r,parent_probes=a.parent_probes,child_probes=a.child_probes,initial=a.initial,step=a.step,min_probes=a.min_probes,max_probes=a.max_probes,stable=a.stable)
  finally:
   if trace:trace.close()
  recall=np.array([len(set(x)&set(y[:10]))/10 for x,y in zip(ans,gt[lo:lo+32])]);row.update(lo=lo,repeat=rep,recall_mean=float(recall.mean()),answer_sha256=hashlib.sha256(ans.tobytes()).hexdigest());rows.append(row)
  np.savez(a.out/f'answers_r{rep}_q{lo}.npz',ids=ans,distances=dist,candidates=cand,recall=recall);(a.out/'rows.json').write_text(json.dumps(rows,indent=2));print(json.dumps({k:row[k] for k in ('kind','lo','repeat','recall_mean','harness_wall_ms','gpu_event_envelopes_ms','logical_completed_ps')}),flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,windows=len(rows),mean_recall=float(np.mean([r['recall_mean'] for r in rows])),scope=('Functional quality only, not simulated closed-loop service' if a.mode=='FUNCTIONAL' else 'Actual GPU decisions + conditional model first-round closed loop')),indent=2))
