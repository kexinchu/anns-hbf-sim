import json,collections,statistics,sys
from pathlib import Path
P=Path(sys.argv[1]).resolve();groups=collections.defaultdict(list)
for l in (P/'runs.jsonl').open():
 r=json.loads(l);groups[r['query'],r['k'],r['tile']].append(r)
result=[]
for key,rr in groups.items():
 assert len(rr)==6 and sorted(r['rep'] for r in rr)==list(range(6)),key
 for field in ['ids','pages','demand_pages','rounds','steps','expanded','max_wave_pages','host_syncs','recall']:
  assert all(r[field]==rr[0][field] for r in rr),(key,field)
 pro=next(r for r in rr if r['profile']);row={k:v for k,v in pro.items() if k not in ['rep','profile','wall_us']}
 row['wall_us']=statistics.median(r['wall_us'] for r in rr if not r['profile']);result.append(row)
traces=collections.defaultdict(list)
for l in (P/'traces.jsonl').open():
 w=json.loads(l);traces[w['query'],w['k'],w['tile']].append(w)
reads=deadline_checks=0
for r in result:
 ws=traces[r['query'],r['k'],r['tile']];assert len(ws)==r['rounds'];allpages=[]
 for w in ws:
  ps=w['pages'];nd=w['ndemand'];assert nd<=4096 and nd<=len(ps)<=nd*(r['k']+1)
  assert ps[:nd]==sorted(ps[:nd]) and ps[nd:]==sorted(ps[nd:]);assert all(0<=p<3333334 for p in ps)
  assert sum(z['n'] for z in w['parts'])==len(ps);allpages+=ps
  if r['mode']:
   dead=w['deadlines_ns'];assert len(dead)==len(ps)
   if r['mode']==1:assert dead==[20000+int((i+1)*4096/3000) for i in range(len(ps))]
   else:
    ranks=collections.defaultdict(list)
    for p,d in zip(ps,dead):
     bank=p%512;rank=(d-int((bank+1)*4096/3000))//20000-1
     assert d==(rank+1)*20000+int((bank+1)*4096/3000) and rank>=0
     ranks[bank].append(rank)
    for rs in ranks.values():assert sorted(rs)==list(range(len(rs)))
   pos=0
   for part,obs in zip(w['parts'],w['observed_ns']):
    chunk=dead[pos:pos+part['n']];assert obs>=max(chunk);pos+=part['n'];deadline_checks+=len(chunk)
 assert len(allpages)==len(set(allpages))==r['pages'];reads+=len(allpages)
 assert r['host_syncs']==r['steps']+2 and r['host_syncs']<100
 r['vectors']=sum(min(3,10000000-3*p) for p in allpages)
# All scoring organizations must retain the same search path/page sets.
by=collections.defaultdict(list)
for r in result:by[r['query'],r['k']].append(r)
for key,rs in by.items():
 for r in rs:
  assert all(r[f]==rs[0][f] for f in ['ids','pages','rounds','steps','demand_pages'])
  assert [w['pages'] for w in traces[r['query'],r['k'],r['tile']]]==[w['pages'] for w in traces[rs[0]['query'],rs[0]['k'],rs[0]['tile']]]
summary=[];agg=collections.defaultdict(list)
for r in result:agg[r['k'],r['tile']].append(r)
for (k,tile),rs in agg.items():
 row=dict(k=k,tile=tile,mode=rs[0]['mode'],queries=len(rs))
 for f in ['wall_us','recall','pages','demand_pages','rounds','steps','expanded','max_wave_pages','host_syncs','vectors','distance_us','compute_us']:row[f]=statistics.mean(r[f] for r in rs)
 row['p95_wall_us']=sorted(r['wall_us'] for r in rs)[int(.95*(len(rs)-1))];row['recall_gate']=row['recall']>=.95;summary.append(row)
(P/'per_query.json').write_text(json.dumps(result));(P/'summary.json').write_text(json.dumps(summary,indent=2));(P/'audit.json').write_text(json.dumps(dict(query_configs=len(result),repeated_answers=True,tile_paths_equal=True,unique_pages=True,profile_reads=reads,deadline_checks=deadline_checks,host_sync_per_round=True),indent=2))
for r in sorted(summary,key=lambda r:(r['k'],r['tile'])):print(r)
