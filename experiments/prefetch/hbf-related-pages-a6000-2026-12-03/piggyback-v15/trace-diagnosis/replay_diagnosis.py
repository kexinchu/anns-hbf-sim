import json,collections,statistics,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;src=p.parent
# Reuse only pure data/score helpers, never execute the prior auditor's runner.
# exec globals/locals must share one namespace for helper references.
ns=dict(__file__=str(src/'audit_search.py'),src=src);exec((src/'audit_search.py').read_text().split('names=sys.argv')[0].replace('p=Path(__file__).resolve().parent;', 'p=src;'),ns)
inv,graph,queries,ids_on,score=[ns[k] for k in ['inv','graph','qs','ids_on','score']]
allrows=[];allwaves={}
for B in (1,8):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}'
  for l in (src/(name+'.jsonl')).open():
   r=json.loads(l);r['run']=name;allrows.append(r)
  ws=collections.defaultdict(list)
  for l in (src/(name+'-waves.jsonl')).open():
   w=json.loads(l);ws[w['query'],w['mode']].append(w)
  allwaves[name]=ws
base={};out=[];pageout=[]
def reconstruct(r,baseline=None):
 ws=allwaves[r['run']][r['query'],r['mode']];query=queries[r['query']];front=[];expanded=set();seen=set();commits=0;proposals={};scored={};specpages=set();used=set();pcommit={};pfirst_expand={};pred={};dom={};sole_spec_demand=0;sole_spec_novel=0;spec_demand=0;all_new_demands=0;first_final=None
 def getscore(pages):
  missing=set(pages)-scored.keys()
  if missing:
   ids=ids_on(sorted(missing));ss=score(ids,query)
   for i,s in zip(ids,ss):scored.setdefault(int(inv[i]//3),[]).append((float(s),int(i)))
  return [z for pg in pages for z in scored[pg]]
 def ordered(a):return sorted(a,key=lambda z:(-z[0],z[1]))
 current_props=[]
 for w in ws:
  if w['event'] in ('control','terminal'):
   chosen=[i for _,i in front if i not in expanded][:64] if commits else []
   for i in chosen:
    pg=int(inv[i]//3);pfirst_expand.setdefault(pg,w['round'])
    if pg in specpages:used.add(pg)
   expanded.update(chosen)
   if w['event']=='terminal':assert not chosen;continue
   demands=set(w['pages'][:w['nd']]);current_props=w['pages'][w['nd']:]
   for pg in current_props:
    assert pg not in proposals
    proposals[pg]=dict(page=pg,proposed_commit=commits+1,proposed_ps=w['t_ps'],spec_commit=None,any_commit=None,entered=False)
   getscore(current_props)
   sources=collections.defaultdict(set)
   if chosen:
    for node,ng in zip(chosen,graph[chosen]):
     parent=int(inv[node]//3)
     for pg in set(map(int,(inv[ng]//3).tolist()))&demands:sources[pg].add(parent)
   for pg in demands:
    pr=sources[pg];pred[pg]=pr
    dom[pg]={pg}|(set.intersection(*(dom.get(x,{x}) for x in pr)) if pr else set())
    if pr&specpages:spec_demand+=1
    if pr and pr<=specpages:
     sole_spec_demand+=1
     if baseline and pg not in baseline['pcommit']:sole_spec_novel+=1
   all_new_demands+=len(demands)
  elif w['event']=='commit':
   commits+=1;pages=w['pages'];nd=w['nd'];dkeys=getscore(pages[:nd]);reference=ordered(front+dkeys)
   ref128=reference[:128];eligible=[z for z in ref128 if z[1] not in expanded][:64]
   for pg in current_props:
    best=ordered(scored[pg])[0];qual128=len(ref128)<128 or (-best[0],best[1])<=(-ref128[-1][0],ref128[-1][1])
    qual64=qual128 and (len(eligible)<64 or (-best[0],best[1])<=(-eligible[-1][0],eligible[-1][1]))
    proposals[pg].update(optimistic_top128=qual128,optimistic_next64=qual64)
   current_props=[]
   front=ordered(front+getscore(pages))[:128]
   fp={int(inv[i]//3) for _,i in front}
   for pg in pages:
    pcommit[pg]=commits
    if pg in proposals:proposals[pg]['any_commit']=commits
   for pg in pages[nd:]:
    specpages.add(pg);dom.setdefault(pg,{pg});pred.setdefault(pg,set());proposals[pg].update(spec_commit=commits,commit_ps=w['t_ps'],entered=pg in fp)
   seen.update(pages)
   if first_final is None and set(r['ids'])<=set(i for _,i in front):first_final=commits
 assert [i for _,i in front[:10]]==r['ids']
 targets={int(inv[i]//3) for i in r['ids']};anc=set();todo=list(targets)
 while todo:
  x=todo.pop()
  if x in anc:continue
  anc.add(x);todo+=list(pred.get(x,set()))
 mandatory_anc=set().union(*(dom.get(t,{t}) for t in targets))
 common=dict(B=r['B'],mode=r['mode'],query=r['query'],run=r['run'])
 for pg,d in proposals.items():
  d.update(common);d['expanded']=pg in used;d['first_expansion_round']=pfirst_expand.get(pg)
  if baseline:
   d['baseline_commit']=baseline['pcommit'].get(pg);d['baseline_answer_ancestor']=pg in baseline['anc'];d['baseline_observed_dominator']=pg in baseline['dom_targets'];d['baseline_expanded']=pg in baseline['pfirst_expand']
  pageout.append(d)
 stats=dict(common,proposed=len(proposals),optimistic_top128=sum(d['optimistic_top128'] for d in proposals.values()),optimistic_next64=sum(d['optimistic_next64'] for d in proposals.values()),spec_committed=len(specpages),entered_at_commit=sum(d['entered'] for d in proposals.values()),later_expanded=len(used),same_wave=sum(d['spec_commit']==d['proposed_commit'] for d in proposals.values()),later_wave=sum(d['spec_commit'] is not None and d['spec_commit']>d['proposed_commit'] for d in proposals.values()),potential64_late=sum(d['optimistic_next64'] and (d['spec_commit'] is None or d['spec_commit']>d['proposed_commit']) for d in proposals.values()),unique_child_demands_from_spec_parents=sole_spec_demand,sole_spec_child_demands_absent_baseline=sole_spec_novel,spec_on_own_answer_ancestry=len(specpages&anc),used_spec_off_own_answer_ancestry=len(used-anc),child_demands_from_spec_parents=spec_demand,total_demands=all_new_demands,rounds=commits,final10_known_wave=first_final,tail_waves=commits-first_final)
 if baseline:
  stats.update(baseline_future_overlap=sum(pg in baseline['pcommit'] for pg in proposals),spec_committed_baseline_overlap=sum(pg in baseline['pcommit'] for pg in specpages),spec_committed_baseline_expanded=sum(pg in baseline['pfirst_expand'] for pg in specpages),spec_on_answer_ancestry=sum(pg in baseline['anc'] for pg in specpages),spec_on_observed_dominators=sum(pg in baseline['dom_targets'] for pg in specpages),spec_earlier_than_baseline=sum(pg in baseline['pcommit'] and pcommit[pg]<baseline['pcommit'][pg] for pg in specpages))
 out.append(stats)
 return dict(pcommit=pcommit,anc=anc,dom_targets=mandatory_anc,pfirst_expand=pfirst_expand)
for r in allrows:
 if r['mode']==0 and r['query'] not in base:base[r['query']]=reconstruct(r)
for r in allrows:
 if r['mode'] in (2,3):reconstruct(r,base[r['query']])
(p/'query-diagnosis.json').write_text(json.dumps(out,indent=2))
with (p/'page-diagnosis.jsonl').open('w') as f:
 for d in pageout:f.write(json.dumps(d)+'\n')
summary=[]
for B in (1,8):
 for m in (2,3):
  rows=[r for r in out if r['B']==B and r['mode']==m];result=dict(B=B,mode=m,n=len(rows))
  result.update({k:statistics.mean(r[k] for r in rows) for k in rows[0] if k not in ['B','mode','query','run']});summary.append(result)
(p/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
