from pathlib import Path
import numpy as np,csv,json,networkx as nx
from collections import defaultdict
R=Path(__file__).resolve().parent
load=lambda split:dict(np.load(R/f'hbf-choice-{split}.npz'))
t=load('tune');z=load('test')
times=list(csv.DictReader((R.parent/'hbf-anns-gate1-2026-11-12/remote-evidence/replay-async-0-queries.csv').open()))
assert [int(r['qid']) for r in times]==list(range(len(z['ids'])))
a=np.array([float(r['arrival_s']) for r in times]);a-=a[0]
cohorts=np.split(np.arange(len(a)),np.where(np.diff(a)>0)[0]+1)
at=a[[c[0] for c in cohorts]];period=at[-1]+np.median(np.diff(at))
result={}
for width in (16,32):
 # calibration-only empirical probability that a certificate can reject a candidate
 def obs(d):
  tau=np.max(d['exact'][:,:10],axis=1)[:,None]
  return (d['approx'][:,10:width]-tau).flatten(),(d['lower'][:,10:width]>tau+1e-10).flatten()
 m,y=obs(t);bins=np.quantile(m,np.arange(1,10)/10);p=np.array([np.mean(y[np.digitize(m,bins)==i]) for i in range(10)])
 costs=defaultdict(list);counter=defaultdict(int)
 for cohort in cohorts:
  raw=z['ids'][cohort,:width];anchors=set((raw[:,:10]//2).flatten())
  items=[]; local=defaultdict(list); joint=defaultdict(list)
  for j,qi in enumerate(cohort):
   tau=z['exact'][qi,:10].max()
   for k in range(10,width):
    idx=int(raw[j,k]);g=idx//7; page=idx//2
    if page in anchors:continue
    ok=z['lower'][qi,k]>tau+1e-10
    pred=p[np.digitize(z['approx'][qi,k]-tau,bins)]
    v=(int(qi),k,g,page,ok,pred);items.append(v);local[qi,g].append(v);joint[g].append(v)
  # Independent expected saved pages: sum per raw page; if multiple consumers
  # all need to be rejected. Ignore savings on raw pages shared by another group.
  def choose(groups):
   uses=defaultdict(set)
   for key,vs in groups.items():
    for v in vs:uses[v[3]].add(key)
   take=set()
   for key,vs in groups.items():
    ps=defaultdict(list)
    for v in vs:ps[v[3]].append(v[5])
    if sum(np.prod(q) for page,q in ps.items() if len(uses[page])==1)>1:take.add(key)
   return take
  solo=set().union(*(choose({k:v for k,v in local.items() if k[0]==qi}) for qi in cohort));both=choose(joint);counter['group_decisions']+=len(local)
  counter['shared_group_decisions']+=sum(len({v[0] for v in joint[g]})>1 for qi,g in local)
  counter['online_reversals']+=sum(((qi,g) in solo)!=(g in both) for qi,g in local)
  def score(selected):
   suffix={g for qi,g in selected}
   rawpages={page for qi,k,g,page,ok,pred in items if (qi,g) not in selected or not ok}
   # verify exact same top ten and ID tie ordering for every query
   for j,qi in enumerate(cohort):
    ids=raw[j];ds=z['exact'][qi,:width]
    keep=[k for k in range(width) if k<10 or (qi,int(ids[k])//7) not in selected or z['lower'][qi,k]<=ds[:10].max()+1e-10]
    assert np.array_equal(ids[np.lexsort((ids,ds))[:10]],ids[keep][np.lexsort((ids[keep],ds[keep]))[:10]])
   return len(anchors)+len(suffix)+len(rawpages),bool(suffix),bool(rawpages)
  plans={'direct':set(),'refine':set(local),'group':solo,'joint':{k for k in local if k[1] in both}}
  # Exact work oracle for this contract: surviving raw pages mandatory.
  # Every other raw-page/suffix-page edge must have at least one endpoint read.
  mandatory={v[3] for v in items if not v[4]};G=nx.DiGraph()
  for _,_,g,page,ok,_ in items:
   if page in mandatory:continue
   G.add_edge('s',('g',g),capacity=1);G.add_edge(('g',g),('p',page),capacity=10**7);G.add_edge(('p',page),'t',capacity=1)
  selected=set()
  if 's' in G:
   cut,(left,right)=nx.minimum_cut(G,'s','t'); selected={k for k in local if ('g',k[1]) in right}
  plans['cover']=selected
  def service(x):
   pages,suffix,tail=x
   return pages/1.6e6+(1+int(suffix)+int(tail))*12e-6
  scored={k:score(v) for k,v in plans.items()}
  # Also consider the no-tail-raw phase alternative if all remaining
  # candidates are excludable (then every required suffix must be read).
  win=min(['direct','cover','refine'],key=lambda k:service(scored[k]))
  counter['oracle_strict_better_cohorts']+=int(service(scored[win])+1e-12<service(scored['joint']))
  counter['cohorts']+=1
  for k in ['direct','refine','group','joint','oracle']:
   v=scored[win if k=='oracle' else k];costs[k].append(service(v))
 def capacity(s,slo):
  s=np.array(s);n=np.array([len(c) for c in cohorts])
  def latency(rate):
   stamps=at/period*len(a)/rate;end=0;lat=[]
   for cycle in range(3):
    for stamp,svc,count in zip(stamps,s,n):
     arrival=stamp+cycle*len(a)/rate;end=max(end,arrival)+svc
     if cycle==2:lat.extend([end-arrival]*count)
   return np.quantile(lat,.99,method='higher')
  low,high=1.,len(a)/s.sum()
  if latency(low)>slo:return None
  for _ in range(35):
   mid=(low+high)/2
   if latency(mid)<=slo:low=mid
   else:high=mid
  return round(low,2)
 result[width]={'counts':dict(counter),'p99_capacity_qps':{k:{str(ms):capacity(v,ms/1000) for ms in [2,5]} for k,v in costs.items()},'work_seconds':{k:sum(v) for k,v in costs.items()}}
print(json.dumps(result,indent=2));(R/'results.json').write_text(json.dumps(result,indent=2))
