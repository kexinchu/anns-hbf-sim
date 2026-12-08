"""Remote train-only bank coloring and validation-selected capacity-preserving random controls."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
from pathlib import Path
from collections import defaultdict
import argparse,json
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
train=np.load(r/'gpu_t2i_train_p256_r1024.npz')['ids'];val=np.load(r/'validation_p256_r1024_trace.npz')['ids'];out=r/'layouts_mapped';out.mkdir(exist_ok=True)
def score(pages):
 q=np.repeat(np.arange(len(pages)),pages.shape[1]);pg=pages.ravel();pairs=np.unique(q.astype('int64')*(int(pg.max())+1)+pg)
 qq=pairs//(int(pg.max())+1);pp=pairs%(int(pg.max())+1)
 load=np.zeros((len(pages),256),dtype='int32');np.add.at(load,(qq,pp%256),1)
 channels=load.reshape(len(pages),16,16).sum(1)
 return float(np.maximum(load.max(1)*2.72+4096/24000,2.72+channels.max(1)*4096/24000).mean())
report={}
for name in ('recursive_geometry','query_metric'):
 layout=np.load(r/'metric_layouts'/f'{name}.npy');n=int(layout.max())+1
 limits=np.bincount(np.arange(n)%256,minlength=256)
 memberships=defaultdict(list)
 for qi,row in enumerate(train):
  for pg in np.unique(layout[row]):memberships[int(pg)].append(qi)
 touched=np.array(sorted(memberships),dtype="int64");slots=[touched[touched%256==b] for b in range(256)];limits=np.array(list(map(len,slots)))
 load=np.zeros((len(train),256),dtype='int32');counts=np.zeros(256,dtype='int32');physical=np.arange(n,dtype="int64")
 for j,pg in enumerate(sorted(memberships,key=lambda p:(-len(memberships[p]),p))):
  qs=memberships[pg];local=load[qs];cost=(local.max(0)*1024+local.sum(0)).astype('int64');cost=cost*1000000+counts;cost[counts>=limits]=10**15
  bank=int(np.argmin(cost));physical[pg]=slots[bank][counts[bank]];counts[bank]+=1;load[qs,bank]+=1
  if j%100000==0:print(name,'mapped',j,flush=True)
 assert np.array_equal(np.sort(physical),np.arange(n))
 np.save(out/(name+'_trainedbank.npy'),physical[layout].astype('int32'))
 best=float('inf');winner=None;scores=[]
 for seed in range(20):
  permutation=np.random.default_rng(20261118+seed).permutation(n)
  value=score(permutation[layout[val]]);scores.append(value)
  if value<best:best=value;winner=permutation;best_seed=seed
 np.save(out/(name+'_randomval.npy'),winner[layout].astype('int32'))
 report[name]=dict(random_seed=20261118+best_seed,validation_resource_floor=best,random_scores=scores,selection='validation resource lower bound proxy, full simulator evaluated after selection',train_queries=len(train))
(r/'bank_selection.json').write_text(json.dumps(report,indent=2))
