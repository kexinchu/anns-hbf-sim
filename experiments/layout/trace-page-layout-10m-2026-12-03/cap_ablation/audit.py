import os,sys,json,hashlib,time,platform,subprocess
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_cap_ablation_20261203");P=Path("/home/kec23008/trace-page-layout-10m-2026-12-03");t=time.monotonic();m=json.loads((P/'inputs.json').read_text());expected=json.loads((P/'independent_gt.json').read_text())['base_first10M_sha256'];h=hashlib.sha256()
with open(m['base'],'rb') as f:
 remaining=10000000*m['D']*4
 while remaining:
  b=f.read(min(16<<20,remaining));assert b;remaining-=len(b);h.update(b)
assert h.hexdigest()==expected
graph_hash=hashlib.sha256()
with open(m['graph'],'rb') as f:
 while block:=f.read(16<<20):graph_hash.update(block)
assert graph_hash.hexdigest()==m['graph_sha256']
files=[];maxcache=0
for p in sorted(D.glob('eval_*_L*.npz')):
 z=np.load(p);a=z['answers'];s=z['stats'];assert np.isfinite(s).all() and (s>=0).all();assert (a<10000000).all();assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0);assert np.all(s[:,5]==s[:,0]*4096);assert np.isin(3*s[:,0]-s[:,2],[0,2]).all();maxcache=max(maxcache,float(s[:,5].max()));files.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),queries=len(a)))
assert len(files) in [64,80]
try:
 gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
except Exception as e:gpus=str(e)
out=dict(pass_=True,base_sha256=h.hexdigest(),files=files,max_logical_cache_bytes=maxcache,seconds=time.monotonic()-t,python=sys.version,numpy=np.__version__,host=platform.node(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],gpu_snapshot=gpus,artifact_directory_bytes=sum(p.stat().st_size for p in D.iterdir() if p.is_file()))
(D/'audit.json').write_text(json.dumps(out,indent=2));print('AUDIT_PASS',len(files),maxcache)
