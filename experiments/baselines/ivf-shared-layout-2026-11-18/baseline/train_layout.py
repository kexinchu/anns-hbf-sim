"""Train-only coaccess grouping, capacity-constrained union, structure-based filler."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--structure',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();ids=np.load(a.trace)['ids'];labels=np.load(a.labels);n=len(labels)
structure=np.load(a.structure);weights=Counter()
for row in ids:
 # Locality within each routed list creates the sparse candidate edge set.
 order=sorted(map(int,row),key=lambda v:(int(labels[v]),int(structure[v]),v))
 for i,u in enumerate(order):
  for v in order[i+1:i+9]:
   if labels[v]!=labels[u]:break
   weights[min(u,v),max(u,v)]+=1
parent={int(v):int(v) for v in np.unique(ids)};size={v:1 for v in parent}
def find(v):
 while parent[v]!=v:
  parent[v]=parent[parent[v]];v=parent[v]
 return v
merges=0
for (u,v),weight in sorted(weights.items(),key=lambda z:(-z[1],z[0])):
 x,y=find(u),find(v)
 if x!=y and size[x]+size[y]<=10:
  if size[x]<size[y]:x,y=y,x
  parent[y]=x;size[x]+=size[y];merges+=1
groups=defaultdict(list)
for v in parent:groups[find(v)].append(v)
# Groups are placed whole; leftover groups share residual capacity when possible.
bins=defaultdict(list);packed=[]
for group in sorted(groups.values(),key=lambda g:(-len(g),min(g))):
 need=len(group);chosen=next((s for s in range(need,11) if bins[s]),None)
 if chosen is None: page=len(packed);packed.append([]);remaining=10
 else:page=bins[chosen].pop();remaining=chosen
 packed[page].extend(group);remaining-=need
 if remaining:bins[remaining].append(page)
seen=np.zeros(n,dtype=bool);seen[list(parent)]=True
filler=np.argsort(structure,kind='stable');filler=iter(filler[~seen[filler]])
for group in packed:
 while len(group)<10:group.append(int(next(filler)))
# Continue natural structural pages for unseen corpus.
remaining=np.fromiter(filler,dtype=np.int64)
page_map=np.empty(n,dtype=np.int32)
for page,group in enumerate(packed):page_map[group]=page
page_map[remaining]=len(packed)+np.arange(len(remaining))//10
counts=np.bincount(page_map)
assert len(counts)==(n+9)//10 and counts.max()==10 and counts.min()==10
np.save(a.output,page_map)
a.output.with_suffix('.json').write_text(json.dumps(dict(train_queries=len(ids),width=ids.shape[1],edges=len(weights),merges=merges,train_vectors=len(parent),pages=len(counts),sha256=hashlib.sha256(page_map.tobytes()).hexdigest(),method='within-list top8 structural-neighbor coaccess weighted capacity10 DSU, full corpus structural filler'),indent=2))
