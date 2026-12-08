import json
from pathlib import Path
r=Path(__file__).resolve().parent;initial=json.loads((r/'pipe_refine_v1.json').read_text());base=initial['cases'][0];out=[];seen=set()
def add(T,codec,nav,L,W=8,mode=2,M=10,sq='off'):
 key=(T,codec,nav,L,W,mode,M,sq)
 if key in seen:return
 seen.add(key);c=json.loads(json.dumps(base));c['id']=f'pipe-finalgrid-{codec}-T{T}-nav{nav}-L{L}-W{W}-mode{mode}-M{M}-{sq}'
 for k,v in [('--threads',T),('--nbr-type',codec),('--index',f'/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/{codec}-nav{nav}/index'),('--L',L),('--width',W),('--mode',mode),('--mem-L',M),('--sqpoll',sq)]:c['args'][c['args'].index(k)+1]=str(v)
 c['features'].update(threads=T,codec=codec,nav=nav,L=L,width=W,mode=mode,mem_L=M,sqpoll=sq);out.append(c)
for T in [1,8]:
 for codec,nav in [('rabitq4',1),('rabitq4',10),('rabitq8',10),('rabitq8',25)]:
  for L in [50,60]:add(T,codec,nav,L)
 add(T,'pq',10,80)
 for codec,nav in [('rabitq4',1),('rabitq8',10)]:
  for L in [20,60]:
   for W in [4,16]:add(T,codec,nav,L,W)
   add(T,codec,nav,L,mode=0)
for L in [20,60]:
 add(8,'rabitq4',1,L,sq='affinity')
 for M in [4,32]:add(8,'rabitq4',1,L,M=M)
(r/'pipe_near_target_v1.json').write_text(json.dumps(dict(phase='pipe_target_adjacent_challenges_v1',split='tune',shuffle_seed=20261201,cases=out),indent=2)+'\n');print(len(out))
