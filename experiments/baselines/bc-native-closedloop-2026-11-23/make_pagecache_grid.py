import json
from pathlib import Path
r=Path(__file__).resolve().parent;x=json.loads((r/'initial_matrix_v1.json').read_text());out=[]
for method in ['starling','octopus']:
 p=next(c for c in x['cases'] if c['id']==f'{method}-nav10-L40')
 for T,allocs in [(8,[(1,20000),(10,6000),(10,60000),(25,40000)]),(1,[(1,40000),(10,20000),(10,80000),(25,60000)])]:
  for nav,pc in allocs:
   for L in [20,30,60]:
    c=json.loads(json.dumps(p));c['id']=f'{method}-pagecache-T{T}-nav{nav}-pc{pc}-L{L}'
    c['adapter']='pagesearch/run_case_pagecache.py'
    for k,v in [('--threads',T),('--nav-percent',nav),('--L',L)]:c['args'][c['args'].index(k)+1]=str(v)
    c['args']+=['--page-cache-pages',str(pc),'--page-cache-artifact',f'/home/kec23008/bc-native-closedloop-20261123/pagesearch/page-cache-artifacts/{method}-nav{nav}-native/page_cache_artifact.json']
    c['features'].update(threads=T,nav=nav,L=L,page_cache_pages=pc,cache_nodes=0,cache_training='native99899_frontier_page_rank',unique_topk_fix=True);out.append(c)
 for T in [1,8]:
  for L in [30,60]:
   c=json.loads(json.dumps(p));c['id']=f'{method}-pagecache-T{T}-nav10-pc0-L{L}';c['adapter']='pagesearch/run_case_pagecache.py'
   for k,v in [('--threads',T),('--L',L)]:c['args'][c['args'].index(k)+1]=str(v)
   c['features'].update(threads=T,L=L,page_cache_pages=0,unique_topk_fix=True);out.append(c)
(r/'pagecache_grid_v1.json').write_text(json.dumps(dict(phase='ordinary_static_page_cache_allocations_v1',split='tune',shuffle_seed=20261202,cases=out),indent=2)+'\n');print(len(out))
