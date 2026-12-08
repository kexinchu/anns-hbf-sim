import json,statistics as st,collections,random,hashlib
from pathlib import Path
import analyze as model
P=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (P/'runs.jsonl').open()]; traces=[json.loads(s) for s in (P/'traces.jsonl').open()]
key=lambda x:(x['tile'],x['related'],x['version'],x['query'])
groups=collections.defaultdict(list)
for x in rows:groups[key(x)].append(x)
tg=collections.defaultdict(list)
for x in traces:tg[key(x)].append(x)
td={}
for k,rs in tg.items():
 assert len(rs)==3
 t=json.loads(json.dumps(rs[0]))
 for other in rs:
  assert other['ids']==t['ids']
  assert [(z['nd'],set(z['pages'])) for z in other['rounds']]==[(z['nd'],set(z['pages'])) for z in t['rounds']]
 for j,z in enumerate(t['rounds']):
  for i,p in enumerate(z['parts']):
   for f in ['gather_us','compute_us']:p[f]=st.median(r['rounds'][j]['parts'][i][f] for r in rs)
 td[k]=t
assert len(groups)==len(td)==21*96
checks=0
for k,rr in groups.items():
 assert sorted(r['rep'] for r in rr)==list(range(9))
 ref=td[k]
 for x in rr:
  for f in ['ids','pages','nround','steps','recall']:assert x[f]==ref[f],(k,f)
  checks+=1
 ref=td[0,k[1],0,k[3]]
 assert td[k]['ids']==ref['ids']
 assert [(z['nd'],set(z['pages'])) for z in td[k]['rounds']]==[(z['nd'],set(z['pages'])) for z in ref['rounds']],k
 ps=[p for z in td[k]['rounds'] for p in z['pages']];assert len(ps)==len(set(ps))==td[k]['pages']
for q in range(80,176):assert td[0,0,0,q]['ids']==td[0,1,0,q]['ids']
# Independent Python event model checks; use complete measured wave inputs, all tile modes.
checks_model=[]
for tile in [0,512,1024]:
 rr=td[tile,1,2,112]['rounds'][2]
 for lat,bw,qd,banks in [(20,3000,256,512),(20,3000,16384,32768),(3,3000,64,128)]:
  x=model.pipeline(rr,tile,lat,bw,qd,banks)[0];y=model.pipeline_reference(rr,tile,lat,bw,qd,banks)[0];assert abs(x-y)<1e-6,(x,y);checks_model.append(abs(x-y))
invalid=[]
result=[]
for k,rr in groups.items():
 t=td[k];wall=st.median(x['wall_us'] for x in rr);payload=sum(model.resident_payload_min(z,k[0]) for z in t['rounds']);residual=wall-payload
 if residual<0:
  invalid.append(dict(config=list(k[:3]),query=k[3],residual_us=residual));continue
 r=dict(tile=k[0],related=k[1],version=k[2],query=k[3],split='tune' if k[3]<112 else 'test',recall=t['recall'],gpu_ms=wall/1000,gpu_repeat_mean_ms=st.mean(x['wall_us'] for x in rr)/1000,payload_min_ms=payload/1000,residual_ms=residual/1000,pages=t['pages'],rounds=t['nround'])
 for name,lat,bw,qd,banks in [('default',20,3000,256,512),('high_parallel',20,3000,16384,32768),('low_latency',3,3000,16384,32768),('high_latency',50,3000,16384,32768)]:
  ps=[model.pipeline(z,k[0],lat,bw,qd,banks) for z in t['rounds']]
  r[name+'_ms']=(residual+sum(x[0] for x in ps))/1000
  r[name+'_read_ms']=sum(x[1] for x in ps)/1000
  r[name+'_compute_ms']=sum(x[2] for x in ps)/1000
  r[name+'_hidden_ms']=sum(x[3] for x in ps)/1000
 result.append(r)
(P/"invalid_model_points.json").write_text(json.dumps(invalid,indent=2))
invalid_configs={tuple(x["config"]) for x in invalid}
result=[r for r in result if (r["tile"],r["related"],r["version"]) not in invalid_configs]
groups={k:v for k,v in groups.items() if k[:3] not in invalid_configs}
summary=[]
for cfg in sorted({k[:3] for k in groups}):
 for split in ['tune','test']:
  rr=[r for r in result if (r['tile'],r['related'],r['version'])==cfg and r['split']==split]
  metrics=[f for f in rr[0] if f.endswith('_ms') or f in ['recall','pages','rounds']]
  s=dict(config=list(cfg),split=split,n=len(rr),**{m:st.mean(r[m] for r in rr) for m in metrics});s['gpu_p95_query_ms']=sorted(r['gpu_ms'] for r in rr)[int(.95*(len(rr)-1))];summary.append(s)
selected=[]
for metric in ['gpu_ms','default_ms','high_parallel_ms','low_latency_ms','high_latency_ms']:
 for family in ['wide','related','wide_overlap','related_overlap']:
  related=family.startswith('related');overlap=family.endswith('overlap')
  cand=[s for s in summary if s['split']=='tune' and bool(s['config'][1])==related and bool(s['config'][0])==overlap and (not related or s['config'][2] in [1,2,3])]
  win=min(cand,key=lambda s:s[metric]);held=next(s for s in summary if s['split']=='test' and s['config']==win['config'])
  selected.append(dict(metric=metric,family=family,tune=win,test=held))
# Bootstrap over paired query medians, not individual repeated samples.
pairs=[];rng=random.Random(123)
for tile in [0,512,1024]:
 for a,b in [((tile,1,0),(tile,1,1)),((tile,1,1),(tile,1,2)),((tile,1,1),(tile,1,3)),((tile,0,0),(tile,1,3)),((tile,0,0),(tile,1,2)),((tile,0,2),(tile,1,2))]:
  aa={r['query']:r for r in result if (r['tile'],r['related'],r['version'])==a and r['split']=='test'};bb={r['query']:r for r in result if (r['tile'],r['related'],r['version'])==b and r['split']=='test'}
  if not aa or not bb:continue
  for metric in ['gpu_ms','default_ms','high_parallel_ms']:
   ds=[bb[q][metric]-aa[q][metric] for q in sorted(aa)];boot=sorted(st.mean(rng.choices(ds,k=len(ds))) for _ in range(2000));pairs.append(dict(a=a,b=b,metric=metric,b_minus_a_ms=st.mean(ds),ci95=[boot[50],boot[1950]]))
audit=dict(timed_queries=len(rows),profile_queries=len(traces),repeated_outputs_checked=checks,trace_equivalence=True,wide_related_ids_equal=True,model_differential_cases=len(checks_model),min_residual_ms=min(r['residual_ms'] for r in result),foreign_gpu_samples=sum(bool(json.loads(s)['foreign']) for s in (P/'guard.jsonl').open()))
for name,value in [('summary',summary),('selected',selected),('per_query',result),('pairs',pairs),('audit',audit)]: (P/(name+'.json')).write_text(json.dumps(value,indent=2))
print(json.dumps(audit,indent=2))
for s in summary:
 if s['split']=='test':print(s['config'],*[round(s[m],6) for m in ['recall','gpu_ms','default_ms','high_parallel_ms','residual_ms']])
