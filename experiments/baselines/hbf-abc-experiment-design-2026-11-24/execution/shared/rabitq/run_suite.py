import hashlib,json,re,struct,subprocess,time
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;out=p/'results';out.mkdir(exist_ok=False)
base=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
with base.open('rb') as f:shape=struct.unpack('<II',f.read(8))
q=np.memmap(base,mode='r',dtype='<f4',offset=8,shape=shape)
gt_path=p.parent/'gt-v3/exact_l2_ids.npy';gt=np.load(gt_path)
index=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/a/rabitq/ninebit/index_b9.bin')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(16<<20),b''):h.update(b)
 return h.hexdigest()
inputs={}
for name,lo,n in [('tune',0,512),('first128',4608,128),('holdout4096',4608,4096)]:
 path=out/(name+'.fbin')
 with path.open('wb') as f:f.write(struct.pack('<II',n,512));f.write(np.asarray(q[lo:lo+n]).tobytes())
 inputs[name]=path
(out/'manifest.json').write_text(json.dumps(dict(source_sha256=sha(p/'driver.cu'),binary_sha256=sha(p/'driver'),index_path=str(index),index_sha256=sha(index),gt_sha256=sha(gt_path),query_sha256=sha(base),input_sha256={k:sha(v) for k,v in inputs.items()},scope='native resident 9-bit IVF-RaBitQ; no HBF/PCIe data feed; 32 ready queries; training-only warmup; native RMM peak plus 64MiB reserve <=8GiB'),indent=2))
def run(name,mode,probe,reps,cohort):
 dest=out/name;cmd=[str(p/'driver'),str(index),str(inputs[cohort]),str(inputs['tune']),str(dest),str(mode),str(probe),str(reps)]
 with (out/(name+'.log')).open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError((name,r.returncode))
 text=(out/(name+'.log')).read_text();match=re.search(r'SEARCH_DONE,(\d+),(\d+),(\d+),(\d+)',text);assert match
 n=int(match[1]);peak=int(match[3]);assert peak+64*1024**2<=8*1024**3
 lo=0 if cohort=='tune' else 4608;rows=[]
 timing=np.genfromtxt(dest/'timeline.csv',delimiter=',',names=True)
 for rep in range(reps):
  ids=np.fromfile(dest/f'rep{rep}.i64',dtype=np.int64).reshape(n,10)
  dist=np.fromfile(dest/f'rep{rep}.f32',dtype=np.float32).reshape(n,10)
  assert np.all((ids>=0)&(ids<10004480)) and np.isfinite(dist).all() and all(len(set(x))==10 for x in ids)
  recall=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt[lo:lo+n])]);np.save(dest/f'rep{rep}.recall.npy',recall)
  tt=timing[timing['rep']==rep]
  rows.append(dict(rep=rep,queries=n,recall=float(recall.mean()),gpu_event_ms=float(tt['gpu_event_us'].sum()/1000),host_wall_ms=float(tt['wall_us'].sum()/1000),external_bytes=0,charged_gpu_peak_bytes=peak+64*1024**2))
 summary=dict(mode=mode,nprobe=probe,batch=32,results=rows,command=cmd)
 (dest/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(dict(name=name,summary=summary)),flush=True)
 return summary
tune=[]
for mode in (2,3):
 for probe in (1792,2048):tune.append(run(f'tune-m{mode}-p{probe}',mode,probe,1,'tune'))
valid=[r for r in tune if r['results'][0]['recall']>=.96];assert valid
best=min(valid,key=lambda r:r['results'][0]['gpu_event_ms'])
(out/'frozen-before-eval.json').write_text(json.dumps(dict(chosen=best,selection='fastest CUDA event envelope among four tune-qualified native B32 configurations; evaluation never selects parameters',tune=tune),indent=2))
run('first128',best['mode'],best['nprobe'],3,'first128')
run('holdout4096',best['mode'],best['nprobe'],1,'holdout4096')
(out/'complete.json').write_text(json.dumps(dict(complete=True,external_read_bytes=0)))
