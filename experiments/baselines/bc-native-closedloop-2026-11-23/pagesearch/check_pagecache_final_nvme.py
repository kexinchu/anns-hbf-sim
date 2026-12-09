#!/usr/bin/env python3
"""Final binary T1/T8 completion-path checks under the shared NVMe lock."""
import csv,hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path('/home/kec23008/bc-native-closedloop-20261123');page=root/'pagesearch'
parent=root/'results/pagecache-final-functional';assert not parent.exists();parent.mkdir()
report={'scope':'Functional zero/mixed/all-hit fixtures only, not performance or distribution evidence. Fixture addresses derive from profile queries to force completion paths. Ordinary benchmark artifacts use independent native training.','cases':{}}
for method in ['starling','octopus']:
 reference=root/'results'/f'pagesearch-preflight-{method}-nav10'
 original=json.loads((reference/'run.json').read_text())['command']
 with (reference/'timeline_L100.csv').open() as f:events=list(csv.DictReader(f))
 for threads in [1,8]:
  for mode in ['none','mixed','all']:
   name=f'{method}-T{threads}-{mode}';dest=parent/name;binary=page/'distinct/bin'/f'{method}-search-distinct'
   cmd=list(original);cmd[3]=str(binary);cmd[cmd.index('-T')+1]=str(threads);cmd[cmd.index('--result_path')+1]=str(dest/'native')
   env=dict(os.environ,LD_LIBRARY_PATH=str(root/'runtime/lib'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(threads),BC_STATS_PREFIX=str(dest/'native'),BC_WARMUP_FILE=str(root/'data/cachetrain.fbin'))
   for key in ['BC_PAGE_CACHE_FILE','BC_PAGE_CACHE_PAGES','BC_CACHE_IDS_IN','BC_CACHE_IDS_OUT','BC_CACHE_TRAIN_ONLY','BC_CACHE_AUDIT_FILE','BC_PROFILE_IO_PREFIX']:env.pop(key,None)
   selected=set()
   if mode!='none':
    fixture=page/'pagecache-fixtures'/f'{method}-{mode}/offsets.bin';env['BC_PAGE_CACHE_FILE']=str(fixture)
    import struct
    raw=fixture.read_bytes();n=struct.unpack('<II',raw[:8])[1];selected=set(struct.unpack('<'+'Q'*n,raw[8:]))
   with (parent/f'{name}.monitor.log').open('w') as f:
    subprocess.run([sys.executable,str(root/'monitor_native.py'),'--output',str(dest),'--lock',str(root/'measurement.lock'),'--budget-mib','512','--',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
   for suffix in ['idx_uint32.bin','dists_float.bin']:assert (dest/f'native_100_{suffix}').read_bytes()==(reference/f'native_100_{suffix}').read_bytes()
   with (dest/'native_L100.csv').open() as f:rows=list(csv.DictReader(f))
   for i,row in enumerate(rows):
    offsets=[int(e['read_offset']) for e in events if int(e['query_local_id'])==i]
    physical=int(row['physical_pages']);hits=int(row['page_cache_hits'])
    assert physical==int(row['completed_pages']) and physical+hits==int(row['n_4k'])==len(offsets)
    assert hits==sum(x in selected for x in offsets)
    if mode=='all':assert physical==0 and int(row['physical_io_batches'])==0
   report['cases'][name]={'threads':threads,'queries':32,'output_byte_parity':True,'offset_derived_hit_miss_counts_exact':True,'submission_completion_exact':True,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'physical_pages':sum(int(r['physical_pages']) for r in rows),'hits':sum(int(r['page_cache_hits']) for r in rows)}
   print(name,'OK',flush=True)
(parent/'PAGECACHE_FINAL_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
