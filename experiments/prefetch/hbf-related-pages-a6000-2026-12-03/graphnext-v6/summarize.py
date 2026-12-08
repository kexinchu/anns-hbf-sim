import json,collections,statistics,sys
from pathlib import Path
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
g=collections.defaultdict(list)
for line in (P/'runs.jsonl').open():
 r=json.loads(line);g[r['query'],r['beam'],r['extra'],r['overlap']].append(r)
results=[];cross=collections.defaultdict(list)
for (q,b,k,o),rr in g.items():
 assert sorted(r['rep'] for r in rr)==[0,1,2,3]
 for metric in ('ids','pages','rounds','expanded','recall'):
  assert all(r[metric]==rr[0][metric] for r in rr),(q,b,k,o,metric)
 pro=next(r for r in rr if r['rep']==3)
 r={z:pro[z] for z in ('query','beam','extra','overlap','pages','rounds','expanded','recall','distance_us','compute_us','gather_us','ids')}
 r['search_rounds']=pro.get('search_rounds',pro['expanded']);r['width']=pro.get('width',1);r['latency_ns']=pro.get('latency_ns',0);r['wall_us']=statistics.median(x['wall_us'] for x in rr if x['rep']<3)
 r['wall_min_us']=min(x['wall_us'] for x in rr if x['rep']<3);r['wall_max_us']=max(x['wall_us'] for x in rr if x['rep']<3)
 results.append(r);cross[q,b,k].append(r)
for key,rr in cross.items():
 for r in rr:assert all(r[z]==rr[0][z] for z in ('ids','pages','rounds','expanded')),(key,'split changes answers')
seen=collections.defaultdict(set);waves=collections.Counter();arrival_checks=0;total_reads=0
for line in (P/'traces.jsonl').open():
 w=json.loads(line);key=(w['query'],w['beam'],w['extra'],w['overlap']);ps=w['pages'];assert 1<=len(ps)<=w['extra']+1
 assert len(set(ps))==len(ps) and not seen[key].intersection(ps);assert sum(p['n'] for p in w['parts'])==len(ps)
 seen[key].update(ps);waves[key]+=1;total_reads+=len(ps)
 if w.get('latency_ns',0):
  for i,p in enumerate(ps):
   minimum=w['latency_ns']*(1+sum(x%512==p%512 for x in ps[:i]))+int((i+1)*4096/3000)
   assert w['arrival_ns'][i]>=minimum,(key,i,w['arrival_ns'][i],minimum)
   arrival_checks+=1
for r in results:
 key=(r['query'],r['beam'],r['extra'],r['overlap']);assert len(seen[key])==r['pages'] and waves[key]==r['rounds'];r['vectors']=sum(min(3,10000000-3*p) for p in seen[key])
agg=collections.defaultdict(list)
for r in results:agg[r['beam'],r['extra'],r['overlap']].append(r)
summary=[]
for (b,k,o),rs in agg.items():
 row=dict(beam=b,extra=k,overlap=o,queries=len(rs),latency_ns=rs[0]['latency_ns'])
 for metric in ('recall','wall_us','pages','rounds','search_rounds','expanded','vectors','distance_us','compute_us','gather_us'):row[metric]=statistics.mean(r[metric] for r in rs)
 summary.append(row)
(P/'per_query.json').write_text(json.dumps(results))
(P/'summary.json').write_text(json.dumps(summary,indent=2))
(P/'audit.json').write_text(json.dumps(dict(queries_configs=len(results),repeated_answers=True,cross_overlap_answers=True,unique_pages=True,round_caps=True,total_profile_reads=total_reads,injected_latency_checks=arrival_checks),indent=2))
for r in sorted(summary,key=lambda r:(r['extra'],r['overlap'],r['beam'])):print(r)
