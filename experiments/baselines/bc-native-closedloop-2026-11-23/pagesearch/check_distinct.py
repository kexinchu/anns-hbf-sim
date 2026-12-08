#!/usr/bin/env python3
"""Replay the actual duplicate-ID regressions, then retain cache controls."""
import csv,hashlib,json,os,shutil,struct,subprocess
from pathlib import Path
import numpy as np
root=Path('/home/kec23008/bc-native-closedloop-20261123');page=root/'pagesearch';out=page/'distinct'
(out/'bin').mkdir(exist_ok=True);checks=out/'checks';checks.mkdir(exist_ok=True)
def mat(p,dtype):
 with p.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(p,dtype=dtype,mode='r',offset=8,shape=(n,d))
base=mat(root/'data/base.fbin','<f4');tune=mat(root/'data/tune.fbin','<f4');gt=mat(root/'data/tune.truth','<u4')
gtd=np.memmap(root/'data/tune.truth',dtype='<f4',mode='r',offset=8+gt.size*4,shape=gt.shape)
qids=[123,235];qp=out/'ties.fbin';tp=out/'ties.truth'
qp.write_bytes(struct.pack('<II',2,128)+np.asarray(tune[qids]).tobytes())
tp.write_bytes(struct.pack('<II',2,100)+np.asarray(gt[qids]).tobytes()+np.asarray(gtd[qids]).tobytes())
report={'scope':'Targeted real tune queries123/235 exposed nonadjacent duplicate IDs across equal distances in native node-cache outputs. HDD functional checks only.','methods':{}}
for method in ['starling','octopus']:
 binary=out/'bin'/f'{method}-search-distinct';shutil.copy2(page/method/'build-native/tests/search_disk_index',binary)
 reference=page/'cachefix/checks'/f'{method}-upstream-cache0'
 original=json.loads((reference/'command.json').read_text())['command'];cases={}
 for label in ['ties-nodecache20000','profile-cache0','profile-allhit']:
  dest=checks/f'{method}-{label}';dest.mkdir();cmd=list(original);cmd[3]=str(binary);cmd[cmd.index('--result_path')+1]=str(dest/'native')
  env=dict(os.environ,LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',BC_STATS_PREFIX=str(dest/'native'))
  for key in ['BC_WARMUP_FILE','BC_PROFILE_IO_PREFIX','BC_PAGE_CACHE_FILE','BC_PAGE_CACHE_PAGES','BC_CACHE_IDS_IN','BC_CACHE_IDS_OUT','BC_CACHE_TRAIN_ONLY']:env.pop(key,None)
  if label.startswith('ties'):
   cmd[cmd.index('--query_file')+1]=str(qp);cmd[cmd.index('--gt_file')+1]=str(tp);cmd[cmd.index('-L')+1]='60';cmd[cmd.index('--num_nodes_to_cache')+1]='20000'
   env['BC_CACHE_IDS_IN']=str(out/f'{method}-native-cache-ids.bin')
  elif label=='profile-allhit':env['BC_PAGE_CACHE_FILE']=str(page/'pagecache/checks'/f'{method}-all/offsets.bin')
  with (dest/'stdout.log').open('w') as so,(dest/'stderr.log').open('w') as se:subprocess.run(cmd,env=env,stdout=so,stderr=se,check=True,timeout=600)
  L=cmd[cmd.index('-L')+1];ids=mat(dest/f'native_{L}_idx_uint32.bin','<u4');dist=mat(dest/f'native_{L}_dists_float.bin','<f4');query=mat(Path(cmd[cmd.index('--query_file')+1]),'<f4')
  assert all(len(set(map(int,row)))==10 for row in ids) and ids.max()<1000000
  exact=np.stack([np.sum((np.asarray(base[row],dtype='f8')-np.asarray(query[i],dtype='f8'))**2,axis=1) for i,row in enumerate(ids)])
  assert np.array_equal(exact,np.asarray(dist,dtype='f8')) and np.all(np.diff(dist,axis=1)>=0)
  if label.startswith('profile'):
   for suffix in ['idx_uint32.bin','dists_float.bin']:assert (dest/f'native_100_{suffix}').read_bytes()==(reference/f'native_100_{suffix}').read_bytes()
  with (dest/f'native_L{L}.csv').open() as f:rows=list(csv.DictReader(f))
  assert all(int(r['n_4k'])==int(r['physical_pages'])+int(r['page_cache_hits']) and int(r['physical_pages'])==int(r['completed_pages']) for r in rows)
  if label=='profile-allhit':assert all(int(r['physical_pages'])==0 for r in rows)
  cases[label]={'queries':len(ids),'unique_top10':True,'fp64_distances_exact':True,'logical_physical_completed_parity':True,'ids':ids.tolist() if label.startswith('ties') else None}
  print(method,label,'OK',flush=True)
 report['methods'][method]={'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'cases':cases}
(out/'DISTINCT_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
