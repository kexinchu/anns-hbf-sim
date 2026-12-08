import numpy as np,json,collections
from pathlib import Path
inv=np.memmap('/home/kec23008/hbf-blockgraph-2026-11-24/inverse.u32','<u4',mode='r');a=np.memmap('paths.bin','<u4',mode='r');pos=0;total=used=0;per=[];byround=collections.defaultdict(lambda:[0,0]);examples=[]
while pos<len(a):
 qi,nw=map(int,a[pos:pos+2]);pos+=2;waves=[];expanded=[]
 for r in range(nw):
  n,m=map(int,a[pos:pos+2]);pos+=2;ps=a[pos:pos+n];pos+=n;pa=a[pos:pos+m];pos+=m;waves.append(ps);expanded.append(inv[pa]//3)
 if qi>=10000:continue
 useful=np.unique(np.concatenate(expanded));n=sum(map(len,waves));total+=n;used+=len(useful);per.append(len(useful)/n)
 for r,ps in enumerate(waves):byround[r][0]+=len(ps);byround[r][1]+=len(np.intersect1d(ps,useful,assume_unique=True))
Path('page_roles.json').write_text(json.dumps({'visited_pages':total,'pages_with_any_eventual_expanded_node':used,'fraction':used/total,'mean_query_fraction':float(np.mean(per)),'by_round_visited_then_eventually_expanded':dict(byround)},indent=2))
