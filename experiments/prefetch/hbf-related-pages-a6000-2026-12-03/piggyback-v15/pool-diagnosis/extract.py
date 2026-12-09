import json,collections,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;src=p.parent
ns=dict(__file__=str(src/'audit_search.py'),src=src);exec((src/'audit_search.py').read_text().split('names=sys.argv')[0].replace('p=Path(__file__).resolve().parent;', 'p=src;'),ns)
inv,graph,queries,ids_on,score=[ns[k] for k in ['inv','graph','qs','ids_on','score']]
ws=collections.defaultdict(list)
for l in (src/'full-b8-r0-waves.jsonl').open():
 w=json.loads(l);ws[w['query'],w['mode']].append(w)
results={(r['query'],r['mode']):r for r in map(json.loads,(src/'full-b8-r0.jsonl').open())}
dirs={}
def directory(pg):
 if pg not in dirs:
  dest=inv[np.asarray(graph[ids_on([pg])]).ravel()]//3;dest=dest[dest!=pg];u,c=np.unique(dest,return_counts=True);ix=np.lexsort((u,-c))[:32];dirs[pg]=list(zip(map(int,u[ix]),map(int,c[ix])))
 return dirs[pg]
def ordered(a):return sorted(a,key=lambda z:(-z[0],z[1]))
# Feature builder has no access to candidate scores or labels.
def features(pool,anchor_edges,anchor_info,deferred,known_scores):
 out=[]
 for pg in pool:
  es=anchor_edges[pg];counts=[x[1] for x in es];rr=[1/(x[2]+1) for x in es]
  aw=sum(count*anchor_info[a]['rank_weight'] for a,count,rank in es)
  other=sum(anchor_info[a]['other_support'] for a,count,rank in es)
  quality=max((anchor_info[a]['known_quality'] for a,count,rank in es),default=0)
  dn=deferred.get(pg,[])
  out.append([np.log1p(sum(counts)),np.log1p(max(counts)),np.log1p(len(es)),max(rr),sum(rr)/len(rr),np.log1p(aw),np.log1p(other),quality,np.log1p(len(dn)),max((known_scores[i] for i in dn),default=0)])
 return np.asarray(out,np.float64)
feature_names=['log_edge_sum','log_edge_max','log_anchor_count','best_reciprocal_dir_rank','mean_reciprocal_dir_rank','log_parent_rank_weighted_edges','log_other_parent_support','best_known_parent_quality','log_deferred_frontier_links','best_deferred_parent_quality']
X=[];Y=[];Q=[];W=[];ORIG=[];BEST=[];PAGE=[];FUT=[];ANC=[];blocks=[];details=[]
for qi in range(144,176):
 cache={}
 def keys(pages):
  missing=set(pages)-cache.keys()
  if missing:
   ids=ids_on(sorted(missing));ss=score(ids,queries[qi])
   for i,s in zip(ids,ss):cache.setdefault(int(inv[i]//3),[]).append((float(s),int(i)))
  return [z for pg in pages for z in cache[pg]]
 # No-prefetch discovery witnesses; labels only.
 front=[];expanded=set();base_commit={};base_exp={};pred={};c=0
 for w in ws[qi,0]:
  if w['event'] in ('control','terminal'):
   chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen)
   for i in chosen:base_exp.setdefault(int(inv[i]//3),w['round'])
   if w['event']=='terminal':continue
   demand=set(w['pages'][:w['nd']]);sources=collections.defaultdict(set)
   for i in chosen:
    for dest in set(map(int,(inv[graph[i]]//3).tolist()))&demand:sources[dest].add(int(inv[i]//3))
   for dest in demand:pred[dest]=sources[dest]
  elif w['event']=='commit':
   c+=1;front=ordered(front+keys(w['pages']))[:128]
   for pg in w['pages']:base_commit[pg]=c
 assert [i for _,i in front[:10]]==results[qi,0]['ids']
 ancestors=set();todo=[int(inv[i]//3) for i in results[qi,0]['ids']]
 while todo:
  pg=todo.pop()
  if pg not in ancestors:ancestors.add(pg);todo+=list(pred.get(pg,set()))
 # Replay actual mode3 trajectory; decisions never feed back into this history.
 front=[];expanded=set();seen=set();attempted=set();c=0;pending=None
 for w in ws[qi,3]:
  if w['event'] in ('control','terminal'):
   unexpanded=[i for _,i in front if i not in expanded];chosen=unexpanded[:64];deferred_ids=unexpanded[64:];expanded.update(chosen)
   if w['event']=='terminal':assert not chosen;continue
   demand=set(w['pages'][:w['nd']]);original=set(w['pages'][w['nd']:])
   if not chosen:assert not original;continue
   anchors=set(map(int,(inv[graph[chosen[0]]]//3).tolist()))&demand
   anchor_info={a:dict(rank_weight=0,other_support=0,known_quality=0.) for a in anchors}
   # Only old-front scores are consulted, before any current demand/candidate scoring.
   span=max(front[0][0]-front[-1][0],1e-12);quality={i:max(0.,min(1.,(s-front[-1][0])/span)) for s,i in front}
   for rank,i in enumerate(chosen):
    for a in set(map(int,(inv[graph[i]]//3).tolist()))&anchors:
     z=anchor_info[a];z['rank_weight']=max(z['rank_weight'],64-rank);z['other_support']+=int(rank>0);z['known_quality']=max(z['known_quality'],quality[i])
   edges=collections.defaultdict(list);reconstructed=set()
   for a in sorted(anchors):
    valid=[]
    for rank,(dest,count) in enumerate(directory(a)):
     if dest in seen or dest in demand or dest in attempted:continue
     valid.append(dest);edges[dest].append((a,count,rank))
    if valid:reconstructed.add(valid[0])
   assert original==reconstructed,(qi,w['round'],'wrong original')
   pool=sorted(edges);assert original<=set(pool)
   deferred=collections.defaultdict(list)
   for i in deferred_ids:
    assert int(inv[i]//3) in seen
    for dest in set(map(int,(inv[graph[i]]//3).tolist()))&set(pool):deferred[dest].append(i)
   xx=features(pool,edges,anchor_info,deferred,quality)
   # Parent rank/quality maxima are constant because all anchors originate at parent1.
   pending=dict(pool=pool,x=xx,original=original,round=w['round'],old_front=list(front),expanded=set(expanded),anchors=len(anchors),deferred_nodes=len(deferred_ids))
   attempted.update(original)
  elif w['event']=='commit':
   c+=1
   if pending is not None:
    b=pending;pool=b['pool'];reference=ordered(b['old_front']+keys(w['pages'][:w['nd']]))[:128];eligible=[z for z in reference if z[1] not in b['expanded']][:64]
    # All candidate exact scores below this line are offline labels/evaluation only.
    keys(pool);best=[ordered(cache[pg])[0] for pg in pool]
    y128=[len(reference)<128 or (-s,i)<=(-reference[-1][0],reference[-1][1]) for s,i in best]
    y64=[a and (len(eligible)<64 or (-s,i)<=(-eligible[-1][0],eligible[-1][1])) for a,(s,i) in zip(y128,best)]
    idx=len(blocks);start=len(Y);K=len(b['original']);n=len(pool)
    X.extend(b['x']);Y.extend(y64);Q.extend([qi]*n);W.extend([idx]*n);ORIG.extend([pg in b['original'] for pg in pool]);BEST.extend([s for s,i in best]);PAGE.extend(pool)
    FUT.extend([base_exp.get(pg,-1)>b['round'] for pg in pool]);ANC.extend([pg in ancestors and base_commit.get(pg,-1)>c-1 for pg in pool])
    # Small reference and all page keys allow exact joint selection evaluation.
    blocks.append(dict(query=qi,wave=c,begin=start,end=start+n,K=K,reference=[[s,i,int(inv[i]//3),i in b['expanded']] for s,i in reference],page_keys=[cache[pg] for pg in pool]))
    details.append(dict(query=qi,wave=c,pool=n,K=K,anchors=b['anchors'],deferred_nodes=b['deferred_nodes'],pool_top128=sum(y128),pool_next64=sum(y64),original_next64=sum(y for pg,y in zip(pool,y64) if pg in b['original']),oracle_budget_upper=min(K,sum(y64)),pool_future_expanded=sum(FUT[-n:]) if n else 0,pool_answer_ancestors=sum(ANC[-n:]) if n else 0))
    pending=None
   front=ordered(front+keys(w['pages']))[:128];seen.update(w['pages'])
 assert [i for _,i in front[:10]]==results[qi,3]['ids']
 print('DONE',qi,'candidates',sum(d['pool'] for d in details if d['query']==qi),flush=True)
np.savez_compressed(p/'candidates.npz',X=np.asarray(X),y=np.asarray(Y),query=np.asarray(Q),wave=np.asarray(W),original=np.asarray(ORIG),best=np.asarray(BEST),page=np.asarray(PAGE),future=np.asarray(FUT),ancestor=np.asarray(ANC))
(p/'blocks.json').write_text(json.dumps(blocks))
(p/'waves.json').write_text(json.dumps(details,indent=2));(p/'features.json').write_text(json.dumps(feature_names,indent=2))
print('SAVED',len(Y),'candidate-wave rows',len(blocks),'waves',flush=True)
