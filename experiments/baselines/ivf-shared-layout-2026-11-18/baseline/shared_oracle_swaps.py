"""Test-informed feasible shared-layout witness, never an optimum certificate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
import numpy as np,json,argparse,time,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--width',type=int,default=512);p.add_argument('--iterations',type=int,default=2000000);p.add_argument('--seed',type=int,default=3819);p.add_argument('--capacity',type=int,default=10);p.add_argument('--record-bytes',type=int,default=384);a=p.parse_args()
t0=time.time();ids=np.load(a.trace)['ids'][:,:a.width];page=np.array(np.load(a.initial),copy=True);n=len(page);capacity=a.capacity
assert capacity*a.record_bytes<=4096 and ids.shape[1]==a.width
assert n%capacity==0 and np.all(np.bincount(page)==capacity)
occupants=np.argsort(page,kind='stable').reshape(-1,capacity);masks={}
for qi,row in enumerate(ids):
    bit=1<<qi
    for v in row:masks[int(v)]=masks.get(int(v),0)|bit
pm={}
for v,mask in masks.items():
    pg=int(page[v]);pm[pg]=pm.get(pg,0)|mask
initial=sum(m.bit_count() for m in pm.values());objective=initial
rng=np.random.default_rng(a.seed);accepted=0
for batch in range(0,a.iterations,10000):
    count=min(10000,a.iterations-batch)
    choices=np.column_stack((rng.integers(len(ids),size=count),rng.integers(a.width,size=count),rng.integers(a.width,size=count),rng.integers(capacity,size=count)))
    for qi,ui,vi,slot in choices:
        u=int(ids[qi,ui]);v=int(ids[qi,vi]);pa=int(page[u]);pb=int(page[v])
        if pa==pb:continue
        victim=int(occupants[pa,slot]);qbit=1<<int(qi)
        if masks.get(victim,0)&qbit:continue
        slots=np.flatnonzero(occupants[pb]==v);assert len(slots)==1;other=int(slots[0])
        olda=pm.get(pa,0);oldb=pm.get(pb,0);newa=0;newb=0
        for j,w in enumerate(occupants[pa]):newa|=masks.get(v if j==slot else int(w),0)
        for j,w in enumerate(occupants[pb]):newb|=masks.get(victim if j==other else int(w),0)
        gain=olda.bit_count()+oldb.bit_count()-newa.bit_count()-newb.bit_count()
        if gain>0:
            occupants[pa,slot]=v;occupants[pb,other]=victim;page[v]=pa;page[victim]=pb;pm[pa]=newa;pm[pb]=newb;objective-=gain;accepted+=1
    if batch%100000==0:print(json.dumps({'attempts':batch+count,'accepted':accepted,'pages_per_query':objective/len(ids),'elapsed_s':time.time()-t0}),flush=True)
assert np.all(np.bincount(page)==capacity)
perquery=np.array([len(np.unique(page[row])) for row in ids]);assert int(perquery.sum())==objective
np.save(a.output,page)
a.output.with_suffix('.json').write_text(json.dumps({'status':'test-informed feasible shared witness, not optimal','host':socket.gethostname(),'trace':str(a.trace),'initial':str(a.initial),'width':a.width,'capacity':capacity,'record_bytes':a.record_bytes,'seed':a.seed,'iterations':a.iterations,'accepted':accepted,'initial_mean_pages':initial/len(ids),'final_mean_pages':objective/len(ids),'relaxed_private_page_lower_bound':int(np.ceil(a.width/capacity)),'pages':len(occupants),'sha256':hashlib.sha256(page.tobytes()).hexdigest(),'elapsed_s':time.time()-t0},indent=2))
