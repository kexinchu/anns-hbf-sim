import json
from pathlib import Path
root=Path(__file__).resolve().parent
base=json.loads((root/'initial_matrix_v1.json').read_text())
b=next(c for c in base['cases'] if c['id']=='aisaq-compact-nc100000-L40')
cases=[]
for T in [8,1]:
 for nc in [175000,400000]:
  for L in [20,40,70,100]:
   for W in [4,8]:
    c=json.loads(json.dumps(b));c['id']=f'aisaq-compact-T{T}-nc{nc}-L{L}-W{W}'
    for key,value in [('--threads',T),('--nodes-cache',nc),('--L',L),('--width',W)]:c['args'][c['args'].index(key)+1]=str(value)
    c['features'].update(threads=T,nodes_cache=nc,L=L,width=W);cases.append(c)
spec={'phase':'aisaq_resident_cache_refine_v1','split':'tune','shuffle_seed':20261124,'cases':cases,'scope':'Tuning only; BFS cache legal upstream. Sample-trained selection separately required.'}
(root/'aisaq_refine_v1.json').write_text(json.dumps(spec,indent=2)+'\n');print(len(cases))
