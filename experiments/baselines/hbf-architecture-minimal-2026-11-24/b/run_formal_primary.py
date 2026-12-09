import os,subprocess,hashlib,json
import numpy as np
from pathlib import Path
r=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b');os.chdir(r)
base={k:v for k,v in os.environ.items() if not k.startswith('BC_')};base.update(CUDA_VISIBLE_DEVICES='1',BC_PREFAULT_HOST='1',BC_EXPANDED_CAP='2048',BC_CACHE_IDS=str(r/'results/train512.onehop.cacheids.u32'))
raw='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin';edge='/home/kec23008/hbf-architecture-minimal-2026-11-24/shared/edges-v3'
cases=[
 ('check_direct_all',512,32,768,32,{'BC_SPLIT_ADJ':'1','BC_RAW_FBIN':raw,'BC_CACHE_PAGES':'480000'},1,0),
 ('formal_r64_cap64_c1',512,4096,768,128,{'BC_SPLIT_ADJ':'1','BC_RAW_FBIN':raw,'BC_RERANK_R':'64','BC_CACHE_PAGES':'775000'},3,1),
 ('formal_r64_cap64_c4',512,4096,768,32,{'BC_SPLIT_ADJ':'1','BC_RAW_FBIN':raw,'BC_RERANK_R':'64','BC_CACHE_PAGES':'775000','BC_CONTEXTS':'4','BC_ASYNC_REFINE':'1'},3,1),
 ('formal_coupled_r64_c4',512,4096,768,32,{'BC_CACHE_PAGES':'1400000','BC_CONTEXTS':'4'},3,1),
 ('tune_geometry32_cap64',0,512,768,128,{'BC_SPLIT_ADJ':'1','BC_RAW_FBIN':raw,'BC_RERANK_R':'64','BC_CACHE_PAGES':'1050000','BC_SEARCH_DEGREE':'32','BC_EDGE_OVERLAY':edge+'/geometry32.u32'},1,1),
 ('tune_local32_cap64',0,512,768,128,{'BC_SPLIT_ADJ':'1','BC_RAW_FBIN':raw,'BC_RERANK_R':'64','BC_CACHE_PAGES':'1050000','BC_SEARCH_DEGREE':'32','BC_EDGE_OVERLAY':edge+'/local32.u32'},1,1),
]
for name,offset,count,L,batch,extra,reps,warm in cases:
 out=r/'results'/name;e=base.copy();e.update(extra);e.update(BC_GATE_SUMMARY=str(out)+'.summary.json',BC_REPS=str(reps),BC_WARMUPS=str(warm))
 cmd=[str(r/'driver'),'/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index','/home/kec23008/hbf-diskann-2026-11-23/laion256_pq','/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',str(offset),str(count),str(L),str(batch),str(out)]
 Path(str(out)+'.command.json').write_text(json.dumps({'cmd':cmd,'env':{k:v for k,v in e.items() if k.startswith('BC_') or k=='CUDA_VISIBLE_DEVICES'},'driver_sha256':hashlib.sha256((r/'driver').read_bytes()).hexdigest(),'scope':'real host-prefaulted RAM + PCIe native CUDA; no HBF hardware'},indent=2)+'\n')
 print('START',name,flush=True)
 with open(str(out)+'.log','w') as f:subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
 subprocess.run(['python3','audit_run.py',str(out),'--offset',str(offset)],check=True,stdout=open(str(out)+'.audit.log','w'))
 if name=='check_direct_all':
  for suffix,dtype in [('ids',np.int32),('dist',np.float32)]:
   assert np.array_equal(np.fromfile(str(out)+'.rep0.'+suffix,dtype),np.fromfile(r/('results/smoke.rep0.'+suffix),dtype)), 'direct adjacency equivalence failed'
 print('DONE',name,flush=True)
