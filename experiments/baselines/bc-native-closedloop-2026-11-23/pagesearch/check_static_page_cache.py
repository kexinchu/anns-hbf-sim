#!/usr/bin/env python3
"""Zero/mixed/all-hit functional fixtures; no performance inference."""
import csv,hashlib,json,os,shutil,struct,subprocess
from pathlib import Path
page=Path('/home/kec23008/bc-native-closedloop-20261123/pagesearch');out=page/'pagecache'
(out/'bin').mkdir(exist_ok=True);checks=out/'checks';checks.mkdir(exist_ok=True)
report={'scope':'HDD functional fixtures use known profile offsets solely to force zero/mixed/all-hit paths, never as benchmark training. Formal hot-page ranks must use independent training artifacts.','methods':{}}
for method in ['starling','octopus']:
 binary=out/'bin'/f'{method}-search-pagecache';shutil.copy2(page/method/'build-native/tests/search_disk_index',binary)
 reference=page/'cachefix/checks'/f'{method}-upstream-cache0'
 cmd=json.loads((reference/'command.json').read_text())['command'];cmd[3]=str(binary)
 trace=page/'correctness'/f'pagesearch-preflight-{method}-nav10/timeline_L100.csv'
 with trace.open() as f:events=list(csv.DictReader(f))
 offsets=sorted(set(int(e['read_offset']) for e in events));modes={}
 for mode,selected in [('none',[]),('mixed',offsets[::2]),('all',offsets)]:
  dest=checks/f'{method}-{mode}';dest.mkdir()
  env=dict(os.environ,LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',BC_STATS_PREFIX=str(dest/'native'))
  for key in ['BC_PAGE_CACHE_FILE','BC_PAGE_CACHE_PAGES','BC_WARMUP_FILE','BC_CACHE_IDS_IN','BC_CACHE_TRAIN_ONLY','BC_PROFILE_IO_PREFIX']:env.pop(key,None)
  if selected:
   fixture=dest/'offsets.bin';fixture.write_bytes(struct.pack('<II',0x31504342,len(selected))+struct.pack('<'+'Q'*len(selected),*selected))
   env.update(BC_PAGE_CACHE_FILE=str(fixture),BC_PAGE_CACHE_PAGES=str(len(selected)))
  cmd[cmd.index('--result_path')+1]=str(dest/'native')
  with (dest/'stdout.log').open('w') as so,(dest/'stderr.log').open('w') as se:subprocess.run(cmd,env=env,stdout=so,stderr=se,check=True,timeout=600)
  for suffix in ['idx_uint32.bin','dists_float.bin']:
   assert (dest/f'native_100_{suffix}').read_bytes()==(reference/f'native_100_{suffix}').read_bytes()
  with (dest/'native_L100.csv').open() as f:rows=list(csv.DictReader(f))
  for i,row in enumerate(rows):
   logical=int(row['n_4k']);physical=int(row['physical_pages']);hits=int(row['page_cache_hits']);done=int(row['completed_pages'])
   es=[int(e['read_offset']) for e in events if int(e['query_local_id'])==i]
   assert logical==len(es) and physical==done and logical==physical+hits
   assert hits==sum(offset in set(selected) for offset in es)
   if mode=='all':assert physical==0 and int(row['physical_io_batches'])==0
  total={k:sum(int(r[k]) for r in rows) for k in ['n_4k','physical_pages','completed_pages','page_cache_hits','physical_io_batches']}
  modes[mode]=dict(output_byte_parity=True,counts=total)
  print(method,mode,total,flush=True)
 report['methods'][method]={'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'modes':modes}
(out/'PAGECACHE_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
