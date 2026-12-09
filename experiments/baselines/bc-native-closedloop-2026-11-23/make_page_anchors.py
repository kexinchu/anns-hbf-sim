import json
from pathlib import Path
root=Path(__file__).resolve().parent;base=json.loads((root/'initial_matrix_v1.json').read_text());cases=[]
for method in ['starling','octopus']:
 p=next(x for x in base['cases'] if x['id']==f'{method}-nav10-L40')
 for nav,nc in [(10,20000),(10,150000),(25,50000)]:
  for L in [20,40,70]:
   c=json.loads(json.dumps(p));c['id']=f'{method}-fixed-T8-nav{nav}-nc{nc}-L{L}'
   c['adapter']='pagesearch/run_case_cachefix.py'
   for k,v in [('--nav-percent',nav),('--cache-nodes',nc),('--L',L)]:c['args'][c['args'].index(k)+1]=str(v)
   c['features'].update(nav=nav,cache_nodes=nc,L=L,cache_training='common',cache_counter='fixed');cases.append(c)
spec={'phase':'page_cache_allocation_anchors_v1','split':'tune','shuffle_seed':20261126,'cases':cases,'scope':'Patched truthful frontier frequency training; no test-based selection. Further native width, use_ratio, nav effort and T1 challenges required.'}
(root/'page_anchors_v1.json').write_text(json.dumps(spec,indent=2)+'\n');print(len(cases))
