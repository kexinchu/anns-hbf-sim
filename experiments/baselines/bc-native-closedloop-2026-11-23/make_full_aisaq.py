import json
from pathlib import Path
root=Path(__file__).resolve().parent;base=json.loads((root/'initial_matrix_v1.json').read_text());proto=next(x for x in base['cases'] if x['id']=='aisaq-compact-nc100000-L40');cases=[]
for method,V,nc in [('full-aisaq',1,0),('full-aisaq',4,0),('full-aisaq',1,100000),('full-aisaq',4,100000),('full-resident',1,100000)]:
 for L in [30,40,70]:
  c=json.loads(json.dumps(proto));c['id']=f'aisaq-{method}-T8-V{V}-nc{nc}-L{L}'
  for k,v in [('--index','/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/aisaq/full/sift'),('--method',method),('--L',L),('--nodes-cache',nc)]:c['args'][c['args'].index(k)+1]=str(v)
  c['args']+=['--vector-width',str(V)];c['features'].update(layout='full',method=method,vector_width=V,nodes_cache=nc,L=L);cases.append(c)
(root/'aisaq_full_v1.json').write_text(json.dumps({'phase':'full_inline_native_challenge_v1','split':'tune','shuffle_seed':20261127,'cases':cases},indent=2)+'\n');print(len(cases))
