import os,subprocess,hashlib,json
from pathlib import Path
r=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b');os.chdir(r)
for variant in ['geometry','local']:
 e={k:v for k,v in os.environ.items() if not k.startswith('BC_')};e.update(CUDA_VISIBLE_DEVICES='1',BC_PREFAULT_HOST='1',BC_EXPANDED_CAP='8192',BC_CACHE_IDS=str(r/'results/train512.onehop.cacheids.u32'),BC_SPLIT_ADJ='1',BC_RAW_FBIN='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin',BC_RERANK_R='128',BC_CACHE_PAGES='1050000',BC_SEARCH_DEGREE='32',BC_EDGE_OVERLAY=f'/home/kec23008/hbf-architecture-minimal-2026-11-24/shared/edges-v3/{variant}32.u32')
 for phase,offset,count,reps in [('tune',0,512,1),('test',512,4096,3)]:
  name=f'{phase}_{variant}32_L1536_R128';out=r/'results'/name;e.update(BC_GATE_SUMMARY=str(out)+'.summary.json',BC_REPS=str(reps),BC_WARMUPS='1')
  cmd=[str(r/'driver'),'/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index','/home/kec23008/hbf-diskann-2026-11-23/laion256_pq','/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',str(offset),str(count),'1536','128',str(out)]
  Path(str(out)+'.command.json').write_text(json.dumps({'cmd':cmd,'env':{k:v for k,v in e.items() if k.startswith('BC_') or k=='CUDA_VISIBLE_DEVICES'},'driver_sha256':hashlib.sha256((r/'driver').read_bytes()).hexdigest(),'scope':'fixed final retuning round, not native robust-pruned R32; host-prefaulted endpoint'},indent=2)+'\n')
  print('START',name,flush=True)
  with open(str(out)+'.log','w') as f:subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['python3','audit_run.py',str(out),'--offset',str(offset)],check=True,stdout=open(str(out)+'.audit.log','w'))
  a=json.loads(Path(str(out)+'.audit.json').read_text());recall=next(v['recall_at10'] for k,v in a.items() if '.rep0.' in k);print('DONE',name,'recall',recall,flush=True)
  if phase=='tune' and recall<.96:print('STOP_SUBSET',variant,'below fixed target',flush=True);break
