import json
from pathlib import Path
root=Path(__file__).resolve().parent
base=json.loads((root/'initial_matrix_v1.json').read_text())
proto=next(x for x in base['cases'] if x['id']=='pipe-pq-nav10-mode2-off-L40')
cases=[];seen=set()
def add(T=8,codec='pq',nav=10,L=40,W=8,M=10,mode=2):
 key=(T,codec,nav,L,W,M,mode)
 if key in seen:return
 seen.add(key);c=json.loads(json.dumps(proto));c['id']=f'pipe-{codec}-T{T}-nav{nav}-L{L}-W{W}-M{M}-mode{mode}-off'
 vals={'--threads':T,'--nbr-type':codec,'--index':f'/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/{codec}-nav{nav}/index','--L':L,'--width':W,'--mem-L':M,'--mode':mode}
 for k,v in vals.items():c['args'][c['args'].index(k)+1]=str(v)
 c['features'].update(threads=T,codec=codec,nav=nav,L=L,width=W,mem_L=M,mode=mode,sqpoll='off');cases.append(c)
for T in [1,8]:
 for codec in ['pq','rabitq4','rabitq8']:
  for L in [20,40,70,100]:add(T=T,codec=codec,L=L)
 for L in [20,70]:
  for W in [4,16,32]:add(T=T,L=L,W=W)
  for M in [4,32]:add(T=T,L=L,M=M)
  add(T=T,L=L,mode=0)
  for codec in ['pq','rabitq4']:add(T=T,codec=codec,nav=1,L=L)
for L in [200,400]:add(codec='rabitq',L=L)
spec={'phase':'pipe_sqpoll_off_native_controls_v1','split':'tune','shuffle_seed':20261125,'cases':cases,'scope':'CQE exact-length guard version required before start. Tune only. All pipeline/beam controls use same hardware resources.'}
(root/'pipe_refine_v1.json').write_text(json.dumps(spec,indent=2)+'\n');print(len(cases))
