import json
from pathlib import Path
r=Path(__file__).resolve().parent;x=json.loads((r/'initial_matrix_v1.json').read_text());out=[]
for method in ['starling','octopus']:
 p=next(c for c in x['cases'] if c['id']==f'{method}-nav10-L40')
 for T in [1,8]:
  for nc in [0,20000,150000]:
   for L in [20,30,60]:
    c=json.loads(json.dumps(p));c['id']=f'{method}-frozen-native-T{T}-nc{nc}-L{L}'
    c['adapter']='pagesearch/run_case_frozen_cache.py'
    for k,v in [('--threads',T),('--cache-nodes',nc),('--L',L)]:c['args'][c['args'].index(k)+1]=str(v)
    if nc:c['args']+=['--cache-artifact',f'/home/kec23008/bc-native-closedloop-20261123/pagesearch/cache-artifacts/{method}-nav10-native-150k/cache_artifact.json']
    c['features'].update(threads=T,cache_nodes=nc,L=L,cache_training='native99899_frozen',cache_counter='fixed');out.append(c)
(r/'page_frozen_v1.json').write_text(json.dumps(dict(phase='native_trained_node_cache_v1',split='tune',shuffle_seed=20261130,cases=out),indent=2)+'\n');print(len(out))
