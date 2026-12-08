"""Incremental multi-query greedy materialization on a shared alternatives DAG.
Calibrate certificate success on tune queries only. Per-page dependencies updated
on evidence; if a raw page spans multiple refine groups it remains live.
An independent oracle solves relaxed page work by weighted bipartite vertex cover.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,heapq
import numpy as np,networkx as nx
R=Path(__file__).resolve().parent
z=np.load(R/'feedback.npz')
t=np.load(R.parent/'hbf-refine-choice/hbf-choice-tune.npz')
source=np.load(R.parent/'hbf-refine-choice/hbf-choice-test.npz')
assert np.array_equal(z['ids'],source['ids']) and np.allclose(z['lb'],source['lower'][:,10:])
margin=(t['approx'][:,10:]-t['exact'][:,:10].max(1)[:,None]).ravel()
ok=(t['lower'][:,10:]>t['exact'][:,:10].max(1)[:,None]+1e-10).ravel()
cuts=np.quantile(margin,np.arange(1,10)/10)
prob=np.array([ok[np.digitize(margin,cuts)==b].mean() for b in range(10)])
z=dict(z);source=dict(source)
def run(batch):
 totals=np.zeros(7,int)
 if batch:
  chunks=[(i,min(batch,len(z['ids'])-i)) for i in range(0,len(z['ids']),batch)]
 else:
  with (R.parent/'hbf-anns-gate1-2026-11-12/remote-evidence/replay-async-0-queries.csv').open() as stream: rr=list(csv.DictReader(stream))
  assert [int(r['qid']) for r in rr]==list(range(len(rr)))
  a=np.array([float(r['arrival_s']) for r in rr]); chunks=[(int(c[0]),len(c)) for c in np.split(np.arange(len(rr)),np.where(np.diff(a)!=0)[0]+1)]
 for start,batch in chunks:
  ids=z['ids'][start:start+batch]; ds=z['exact'][start:start+batch]
  anchors=set((ids[:,:10]//2).ravel()); groups=defaultdict(lambda:defaultdict(list));pages=defaultdict(set)
  survive=set()
  for j,row in enumerate(ids):
   tau=ds[j,:10].max()
   for k,i in enumerate(row[10:]):
    raw,ref=int(i)//2,int(i)//7
    if raw in anchors:continue
    # pre-read prediction uses approximate score only
    p=float(prob[np.digitize(source['approx'][start+j,k+10]-tau,cuts)])
    groups[ref][raw].append((p,z['lb'][start+j,k]>tau+1e-10))
    pages[raw].add(ref)
    if z['lb'][start+j,k]<=np.partition(ds[j],9)[9]+1e-10:survive.add(raw)
  # Maintaining one memoized raw node per shared page, and fetch once when
  # aggregate expected savings exceeds one page. After feedback revisit
  # only raw nodes depending on this refinement. Positive gains decrease or
  # increase only at their incident alternatives.
  live={p:set(gs) for p,gs in pages.items()}; fetched=set();blocked=set()
  page_prob={(g,r):float(np.prod([p for p,_ in vs])) for g,rr in groups.items() for r,vs in rr.items()}
  def value(g):
   return sum(page_prob[g,r] for r in groups[g] if r not in blocked and live[r]=={g})-1
  heap=[(-value(g),g) for g in groups];heapq.heapify(heap)
  while heap:
   neg,g=heapq.heappop(heap)
   if g in fetched or abs(-neg-value(g))>1e-10:continue
   if -neg<=1e-12:break
   fetched.add(g);affected=set()
   for r,vs in groups[g].items():
    if any(not good for _,good in vs):blocked.add(r)
    live[r].discard(g);affected.update(live[r])
   for other in affected:heapq.heappush(heap,(-value(other),other))
  direct=len(anchors)+len(pages)
  spent=len(anchors)+len(fetched)+sum(bool(gs) or r in blocked for r,gs in live.items())
  G=nx.DiGraph();G.add_nodes_from(['s','t'])
  for r,gs in pages.items():
   if r in survive:continue
   G.add_edge(('r',r),'t',capacity=1)
   for g in gs:
    G.add_edge('s',('f',g),capacity=1);G.add_edge(('f',g),('r',r),capacity=1e8)
  G.remove_nodes_from(['s','t'])
  left={g for g in G if g[0]=='f'}
  cost=len(nx.algorithms.bipartite.maximum_matching(G.to_undirected(),top_nodes=left))//2
  oracle=len(anchors)+len(survive)+int(cost)
  assert oracle<=min(direct,spent)
  totals+=np.array([direct,spent,len(fetched),oracle,direct-oracle,direct>oracle,len(groups)])
 return totals.tolist()
results={b:run(b) for b in [0,1,16,128]}
(R/'choice.json').write_text(json.dumps(results,indent=2));print(results)
