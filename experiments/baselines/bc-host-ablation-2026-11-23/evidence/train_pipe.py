#!/usr/bin/env python3
import os,subprocess,json,hashlib,struct
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');out=r/'host-ablation-v1'
train=r/'pagesearch/training/sift1m_sample_data.bin'
manifest=dict(training_input=str(train),sha256=hashlib.sha256(train.read_bytes()).hexdigest(),shape=struct.unpack('<II',train.read_bytes()[:8]),cases=[])
assert manifest['shape']==(99899,128)
for nav in [10,50]:
 d=out/f'train-pipe-nav{nav}';rank=out/f'pipe-nav{nav}-rank.bin'
 assert not d.exists() and not rank.exists()
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='8',PIPEANN_SCRATCH_THREADS='8',BC_SQPOLL_POLICY='off',BC_TRAIN_RANK_OUT=str(rank),LD_LIBRARY_PATH=str(r/'runtimes/pipeann/lib'))
 for k in ['BC_WARMUP_FILE','BC_PIPE_CACHE_RANK','BC_PIPE_CACHE_PAGES','PIPEANN_OUTPUT','PIPEANN_TRACE_LIMIT']:env.pop(k,None)
 cmd=['taskset','-c','32-39',str(out/'bin/pipe-host'),'float',f'/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/rabitq8-nav{nav}/index','8','8',str(train),'null','10','l2','rabitq8','2','10','60']
 with (out/f'train-pipe-nav{nav}.driver.log').open('w') as f:
  res=subprocess.run(['python3',str(r/'monitor_native.py'),'--output',str(d),'--lock',str(r/'measurement.lock'),'--budget-mib','512','--timeout','1800','--',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT)
 assert res.returncode==0
 raw=rank.read_bytes();magic,n=struct.unpack('<II',raw[:8]);assert magic==0x31504342 and len(raw)==8+n*8
 manifest['cases'].append(dict(nav=nav,rank=str(rank),sha256=hashlib.sha256(raw).hexdigest(),positive_pages=n,command=cmd,run=json.loads((d/'run.json').read_text())))
 (out/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(nav,n,flush=True)
