import json, collections, statistics, importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('model',P/'analyze.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
groups=collections.defaultdict(list)
for l in (P/'runs.jsonl').open():
 r=json.loads(l)
 if r['rep']>=0:groups[(r['query'],r['extra'],r['rule'],r['overlap'],r['budget'])].append(r)
trace=collections.defaultdict(list)
for l in (P/'traces.jsonl').open():
 r=json.loads(l);trace[(r['query'],r['extra'],r['rule'],r['overlap'])].append(r)
result=[];checks=0;invalid=[]
for key,rr in groups.items():
 q,ex,rule,ov,budget=key
 if sorted(r['rep'] for r in rr)!=[0,1,2,3]:continue
 assert all(r['ids']==rr[0]['ids'] and r['rounds']==rr[0]['rounds'] for r in rr)
 waves=[];n=0
 for w in trace[key[:4]]:
  assert 1<=len(w['pages'])<=1+ex<=17
  assert sum(z['n'] for z in w['parts'])==len(w['pages'])
  waves.append(w);n+=len(w['pages'])
  if n==budget:break
 assert n==budget and len(waves)==rr[0]['rounds']
 pages=[p for w in waves for p in w['pages']]
 assert len(set(pages))==budget and all(0<=p<3333334 for p in pages)
 wall=statistics.median(r['wall_us'] for r in rr if r['rep']<3)
 resident=sum(m.resident_payload_min(w,ov) for w in waves)
 residual=wall-resident
 if residual<0:
  invalid.append(dict(key=key,residual_us=residual));continue
 row=dict(query=q,extra=ex,rule=rule,overlap=ov,budget=budget,rounds=len(waves),recall=rr[0]['recall'],wall_us=wall,
          residual_us=residual,distance_us=sum(z['distance_us'] for w in waves for z in w['parts']),
          compute_us=sum(z['compute_us'] for w in waves for z in w['parts']),ids=rr[0]['ids'])
 for lat in (3,20,50):
  row[f'model_{lat}_us']=residual+sum(m.pipeline(w,ov,lat,3000,256,512)[0] for w in waves)
 # Independent event-engine differential for representative actual rounds.
 if checks<30:
  w=waves[-1];a=m.pipeline(w,ov,20,3000,256,512)[0];b=m.pipeline_reference(w,ov,20,3000,256,512)[0]
  assert abs(a-b)<1e-7;checks+=1
 result.append(row)
(P/'per_query.json').write_text(json.dumps(result))
summary=[]
for split,lo,hi in [('tune',80,96),('test',112,144)]:
 gg=collections.defaultdict(list)
 for r in result:
  if lo<=r['query']<hi:gg[(r['extra'],r['rule'],r['overlap'],r['budget'])].append(r)
 for config,rs in gg.items():
  row=dict(split=split,extra=config[0],rule=config[1],overlap=config[2],budget=config[3],queries=len(rs))
  for k in ('recall','rounds','wall_us','distance_us','compute_us','residual_us','model_3_us','model_20_us','model_50_us'):row[k]=statistics.mean(r[k] for r in rs)
  summary.append(row)
(P/'summary.json').write_text(json.dumps(summary,indent=2))
(P/'audit.json').write_text(json.dumps(dict(repeated_answers=True,unique_pages=True,page_cap=True,model_differentials=checks,invalid=invalid,points=len(result)),indent=2))
for rule in range(4):
 good=[s for s in summary if s['split']=='tune' and s['recall']>=.95 and (s['rule']==rule or s['extra']==0)]
 print('BEST',rule,min(good,key=lambda r:r['model_20_us']) if good else 'NO QUALIFYING POINT')
print('audit',checks,'invalid',len(invalid))
