#!/usr/bin/env python3
"""Freeze the first tuning-only native allocation screen before NVMe results."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
nv='/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123'
cases=[]
def add(name,family,adapter,args,features):
 cases.append(dict(id=name,family=family,adapter=adapter,args=['--kind','timing','--threads','8',*map(str,args)],features=dict(threads=8,**features)))
for codec in ['pq','rabitq','rabitq4','rabitq8']:
 for nav in [1,10]:
  for L in [40,100]:
   add(f'pipe-{codec}-nav{nav}-L{L}','pipeann','runtimes/pipeann/run_case.py',
    ['--index',f'{nv}/pipeann/variants/{codec}-nav{nav}/index','--nbr-type',codec,'--width',8,'--L',L,'--mem-L',10,'--mode',2,'--sqpoll','affinity'],
    dict(codec=codec,nav=nav,L=L,width=8,mem_L=10,mode=2,sqpoll='affinity'))
for mode,sq in [(2,'off'),(0,'off')]:
 for L in [40,100]:
  add(f'pipe-pq-nav10-mode{mode}-{sq}-L{L}','pipeann','runtimes/pipeann/run_case.py',
   ['--index',f'{nv}/pipeann/variants/pq-nav10/index','--nbr-type','pq','--width',8,'--L',L,'--mem-L',10,'--mode',mode,'--sqpoll',sq],
   dict(codec='pq',nav=10,L=L,width=8,mem_L=10,mode=mode,sqpoll=sq))
for method in ['starling','octopus']:
 for nav in [1,10,25]:
  for L in [40,100]:
   add(f'{method}-nav{nav}-L{L}',method,'pagesearch/run_case.py',
    ['--index',f'{nv}/pagesearch/indexes','--method',method,'--width',16,'--L',L,'--mem-L',16,'--nav-percent',nav,'--cache-nodes',0,'--use-ratio',1],
    dict(nav=nav,L=L,width=16,mem_L=16,cache_nodes=0,use_ratio=1.0))
 for L in [40,100]:
  add(f'{method}-nav10-halfpage-L{L}',method,'pagesearch/run_case.py',
   ['--index',f'{nv}/pagesearch/indexes','--method',method,'--width',16,'--L',L,'--mem-L',16,'--nav-percent',10,'--cache-nodes',0,'--use-ratio',.5],
   dict(nav=10,L=L,width=16,mem_L=16,cache_nodes=0,use_ratio=.5))
for cache in [0,50000,100000]:
 for L in [40,100]:
  add(f'aisaq-compact-nc{cache}-L{L}','aisaq','aisaq/run_case.py',
   ['--index',f'{nv}/aisaq/compact/sift','--method','compact-resident','--width',8,'--L',L,'--nodes-cache',cache],
   dict(layout='compact',method='compact-resident',L=L,width=8,nodes_cache=cache))
for cache in ['0','32M']:
 for L in [40,100]:
  add(f'aisaq-auto-pq{cache}-L{L}','aisaq','aisaq/run_case.py',
   ['--index',f'{nv}/aisaq/auto/sift','--method','auto-aisaq','--width',8,'--L',L,'--vector-width',4,'--pq-cache',cache,'--pq-page-cache','4M'],
   dict(layout='auto',method='auto-aisaq',L=L,width=8,vector_width=4,pq_cache=cache,pq_page_cache='4M',nodes_cache=0))
for L in [40,100]:
 add(f'aisaq-auto-v1-pq32M-L{L}','aisaq','aisaq/run_case.py',
  ['--index',f'{nv}/aisaq/auto/sift','--method','auto-aisaq','--width',8,'--L',L,'--vector-width',1,'--pq-cache','32M','--pq-page-cache','4M'],
  dict(layout='auto',method='auto-aisaq',L=L,width=8,vector_width=1,pq_cache='32M',pq_page_cache='4M',nodes_cache=0))
spec={'phase':'initial_allocation_screen_v1','split':'tune','shuffle_seed':20261123,'cases':cases,
 'scope':'Tune256 only, identical512-querywarmup. No selection on profile/test. Full-inline AiSAQ, graph-cache/page allocation and widths are additional required adaptive stages before final selection. Cap512MiB admission observed, same measured point can also be feasible under256MiB.'}
out=root/'initial_matrix_v1.json';assert not out.exists();out.write_text(json.dumps(spec,indent=2)+'\n');print(len(cases))
