import json
from pathlib import Path
r=Path(__file__).resolve().parent;x=json.loads((r/'initial_matrix_v1.json').read_text());p=next(c for c in x['cases'] if c['id']=='aisaq-compact-nc100000-L40');out=[]
def add(T=8,nc=175000,L=35,W=8,policy='hybrid',method='compact-resident',V=4):
 c=json.loads(json.dumps(p));layout=method.split('-')[0];c['id']=f'aisaq-plus-{method}-{policy}-T{T}-nc{nc}-L{L}-W{W}-V{V}';c['adapter']='aisaq/run_case_cacheplus.py'
 for k,v in [('--index',f'/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/aisaq/{layout}/sift'),('--method',method),('--nodes-cache',nc),('--L',L),('--width',W),('--threads',T)]:c['args'][c['args'].index(k)+1]=str(v)
 c['args']+=['--cache-policy',policy,'--vector-width',str(V)];c['features'].update(threads=T,layout=layout,method=method,nodes_cache=nc,L=L,width=W,cache_policy=policy,vector_width=V);out.append(c)
for T in [1,8]:
 for nc in [175000,400000]:
  for L in [30,35,70]:
   for W in [4,8]:add(T,nc,L,W)
  for L in [35,70]:
   add(T,nc,L,16);add(T,nc,L,8,'bfs-uncapped')
 for L in [30,70]:
  add(T,0,L,8,'bfs');add(T,100000,L,8,'bfs')
for nc in [50000,125000]:
 for L in [35,70]:add(nc=nc,L=L,method='full-aisaq')
for L in [35,70]:add(nc=125000,L=L,method='full-resident')
for nc in [175000,400000]:
 for L in [35,70]:add(nc=nc,L=L,method='auto-resident')
(r/'aisaq_cacheplus_v1.json').write_text(json.dumps(dict(phase='ordinary_cache_strong_controls_v1',split='tune',shuffle_seed=20261129,cases=out),indent=2)+'\n');print(len(out))
