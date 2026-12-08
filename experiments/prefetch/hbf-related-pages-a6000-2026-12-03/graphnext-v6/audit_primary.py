import json,collections,sys
from pathlib import Path
P=Path(__file__).resolve().parent
rows=[]
for name in ('primary0-hard','primary20-hard','primary0','primary20'):
 rows+=json.loads((P/name/'per_query.json').read_text())
g=collections.defaultdict(list)
for r in rows:g[r['query'],r['beam'],r['extra'],r['overlap']].append(r)
for key,rs in g.items():
 assert len(rs)==2 and sorted(r['latency_ns'] for r in rs)==[0,20000]
 for metric in ('ids','pages','rounds','expanded','search_rounds','recall'):
  assert rs[0][metric]==rs[1][metric],(key,metric)
qs={r['query'] for r in rows};refpath=P/'native_v4_reference.jsonl'
if not refpath.exists():
 with refpath.open('w') as out:
  for line in Path('/dev/shm/hbf-related-pages-retry-v4-20261203/traces.jsonl').open():
   r=json.loads(line)
   if r['query'] in qs and r['rep']==0 and r['tile']==0 and r['version']==3 and r['related']==0:out.write(line)
ref={}
for l in refpath.open():
 r=json.loads(l);ref[r['query']]=r
assert set(ref)==qs
actual=collections.defaultdict(set)
for folder in ('primary0-hard','primary0'):
 for l in (P/folder/'traces.jsonl').open():
  w=json.loads(l)
  if not w['extra']:actual[w['query']].update(w['pages'])
for r in rows:
 if r['extra']==0 and r['latency_ns']==0:
  rr=ref[r['query']];assert r['ids']==rr['ids'] and r['pages']==rr['pages'] and r['recall']==rr['recall']
  assert actual[r['query']]==set(p for w in rr['rounds'] for p in w['pages'])
# Whole-vs-split comparisons and per-mode exact output preservation.
pairs=collections.defaultdict(list)
for r in rows:
 if r['extra']==4:pairs[r['query'],r['latency_ns']].append(r)
for key,rr in pairs.items():
 assert len(rr)==2
 for metric in ('ids','pages','rounds','expanded','search_rounds'):assert rr[0][metric]==rr[1][metric],(key,metric)
(P/'primary_per_query.json').write_text(json.dumps(rows))
summary=[];agg=collections.defaultdict(list)
for r in rows:agg[r['latency_ns'],r['extra'],r['overlap']].append(r)
import statistics,random
for (lat,k,o),rs in agg.items():
 d=dict(latency_ns=lat,extra=k,overlap=o,queries=len(rs),beam=128,width=64)
 for metric in ('recall','wall_us','pages','rounds','search_rounds','expanded','vectors','distance_us','compute_us','gather_us'):d[metric]=statistics.mean(r[metric] for r in rs)
 d['p95_query_wall_us']=sorted(r['wall_us'] for r in rs)[int(.95*(len(rs)-1))];d['meets_recall95']=d['recall']>=.95;summary.append(d)
(P/'primary_summary.json').write_text(json.dumps(summary,indent=2))
# Paired query bootstrap, descriptive uncertainty for this reused pilot sample.
rng=random.Random(61203);ci=[]
for lat in (0,20000):
 base={r['query']:r for r in rows if r['latency_ns']==lat and not r['extra']}
 for k,o in ((1,0),(2,0),(3,0),(4,0),(4,1)):
  cand={r['query']:r for r in rows if r['latency_ns']==lat and r['extra']==k and r['overlap']==o}
  delta=[base[q]['wall_us']-cand[q]['wall_us'] for q in sorted(qs)]
  vals=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(2000))
  ci.append(dict(latency_ns=lat,extra=k,overlap=o,mean_saved_us=statistics.mean(delta),paired_bootstrap95_us=[vals[50],vals[1949]]))
for lat in (0,20000):
 a={r['query']:r for r in rows if r['latency_ns']==lat and r['extra']==3 and not r['overlap']}
 b={r['query']:r for r in rows if r['latency_ns']==lat and r['extra']==4 and not r['overlap']}
 delta=[a[q]['wall_us']-b[q]['wall_us'] for q in sorted(qs)]
 vals=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(2000))
 ci.append(dict(latency_ns=lat,comparison='k3 minus k4',mean_saved_us=statistics.mean(delta),paired_bootstrap95_us=[vals[50],vals[1949]]))
(P/'paired_differences.json').write_text(json.dumps(ci,indent=2))
(P/'primary_audit.json').write_text(json.dumps(dict(query_count=len(qs),latency_mode_pairs=len(g),split_pairs=len(pairs),baseline_matches_v4_queries=len(ref),baseline_page_sets_equal=True),indent=2))
print('PRIMARY AUDIT PASS',len(qs));print(json.dumps(summary,indent=2))
