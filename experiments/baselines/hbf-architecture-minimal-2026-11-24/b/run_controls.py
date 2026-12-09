import os,subprocess,json,time,argparse,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--gpu',default='0');p.add_argument('--count',type=int,default=4096);p.add_argument('--batch',type=int,default=4096);p.add_argument('--tag',default='budget');p.add_argument('--delays',default='0,1000');p.add_argument('--reps',type=int,default=3);p.add_argument('--contexts',type=int,default=1);p.add_argument('--offset',type=int,default=512);p.add_argument('--coupled-cache',type=int,default=1140000);p.add_argument('--split-cache',type=int,default=480000);p.add_argument('--packed',action='store_true');p.add_argument('--only',choices=['both','coupled','split'],default='both');a=p.parse_args()
r=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b');os.chdir(r)
for delay in map(int,a.delays.split(',')):
 for name,split,cap in [('coupled',False,a.coupled_cache),('split',True,a.split_cache)]:
  if a.only!='both' and name!=a.only:continue
  tag=f'{a.tag}_{name}_q{a.count}_b{a.batch}_c{a.contexts}_d{delay}';out=r/'results'/tag;e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=a.gpu,BC_EXPANDED_CAP='2048',BC_CONTEXTS=str(a.contexts),BC_CACHE_IDS=str(r/'results/train512.onehop.cacheids.u32'),BC_CACHE_PAGES=str(cap),BC_WARMUPS='1',BC_REPS=str(a.reps),BC_FEEDBACK_US=str(delay),BC_GATE_SUMMARY=str(out)+'.summary.json')
  if split:e['BC_SPLIT_ADJ']='1'
  if split and a.packed:e['BC_RAW_FBIN']='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin'
  cmd=[str(r/'driver'),'/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index','/home/kec23008/hbf-diskann-2026-11-23/laion256_pq','/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',str(a.offset),str(a.count),'768',str(a.batch),str(out)]
  meta={'driver_sha256':hashlib.sha256((r/'driver').read_bytes()).hexdigest(),'cmd':cmd,'env':{k:v for k,v in e.items() if k.startswith('BC_') or k=='CUDA_VISIBLE_DEVICES'},'scope':'actual host-memory PCIe endpoint, diagnostic visibility delay; no HBF hardware'};Path(str(out)+'.command.json').write_text(json.dumps(meta,indent=2)+'\n')
  with open(str(out)+'.log','w') as f:subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['python3','audit_run.py',str(out),'--offset',str(a.offset)],check=True,stdout=open(str(out)+'.audit.log','w'))
  print(tag,flush=True)
