#!/usr/bin/env python3
"""Same 99,899 training vectors in two processes to respect 512MiB construction peak."""
import os,subprocess,json,hashlib,struct,collections
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');out=r/'host-ablation-v1'
src=r/'pagesearch/training/sift1m_sample_data.bin';raw=src.read_bytes();n,dim=struct.unpack('<II',raw[:8]);assert (n,dim)==(99899,128)
parts=[]
for i,(lo,hi) in enumerate([(0,50000),(50000,n)]):
 q=out/f'train-nav50-part{i}.fbin';assert not q.exists();q.write_bytes(struct.pack('<II',hi-lo,dim)+raw[8+lo*dim*4:8+hi*dim*4]);parts.append((q,lo,hi))
del raw
manifest=dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),parts=[])
for i,(q,lo,hi) in enumerate(parts):
 dest=out/f'train-nav50-bounded-{i}';rank=out/f'train-nav50-bounded-{i}.bin'
 assert not dest.exists()
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='8',PIPEANN_SCRATCH_THREADS='8',BC_SQPOLL_POLICY='off',BC_TRAIN_RANK_OUT=str(rank),LD_LIBRARY_PATH=str(r/'runtimes/pipeann/lib'))
 cmd=['taskset','-c','32-39',str(out/'bin/pipe-host'),'float','/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/rabitq8-nav50/index','8','8',str(q),'null','10','l2','rabitq8','2','10','60']
 with (out/f'train-nav50-bounded-{i}.driver.log').open('w') as f:
  p=subprocess.run(['python3',str(r/'monitor_native.py'),'--output',str(dest),'--lock',str(r/'measurement.lock'),'--budget-mib','512','--timeout','1800','--',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT)
 assert p.returncode==0
 run=json.loads((dest/'run.json').read_text());assert run['measured_budget_pass']
 manifest['parts'].append(dict(lo=lo,hi=hi,input_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),rank=str(rank),run=run))
freq=collections.Counter()
for part in manifest['parts']:
 for line in Path(part['rank']+'.counts.csv').read_text().splitlines()[1:]:
  off,count=map(int,line.split(','));freq[off]+=count
rank=out/'pipe-nav50-rank-budget.bin';assert not rank.exists();ids=sorted(freq,key=lambda x:(-freq[x],x))
rank.write_bytes(struct.pack('<II',0x31504342,len(ids))+struct.pack('<'+'Q'*len(ids),*ids))
manifest.update(rank_sha256=hashlib.sha256(rank.read_bytes()).hexdigest(),positive_pages=len(ids),training_queries=n)
(out/'training-nav50-budget.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('bounded training complete',len(ids),flush=True)
