import json,pathlib,sys,numpy as np
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'records.json').read_text());sel=json.loads((p/'selection.json').read_text());metrics=['recall','rounds','dependency_batches','hbf_pages','hbf_bytes','exact_evaluations','pq_evaluations','pruned_nodes'];rows=[]
for c in sel:
 a=[v for v in r if v['split']=='validation' and v['variant']==c['variant'] and v['beam']==c['beam']]
 assert len(a)==96
 rows.append(dict(c,**{m:float(np.mean([v[m] for v in a])) for m in metrics},truncated=sum(v['truncated'] for v in a)))
for c in rows:
 b=next(x for x in rows if x['variant']=='reordered-k0' and x['target']==c['target']);c['matched']=min(c['recall'],b['recall'])>=c['target'] and abs(c['recall']-b['recall'])<=.005
 c['ratios_vs_reordered_k0']={m:c[m]/b[m] for m in metrics if m not in ['recall','pruned_nodes']}
lat={}
for fn in ['cpu-latency.json','gpu-latency.json','wire-latency.json']:
 if not (p/fn).exists():continue
 data=json.loads((p/fn).read_text());rr=data['records'];stats=[]
 for name in sorted({v['variant'] for v in rr}):
  a=[v for v in rr if v['variant']==name];times=np.array([v['e2e_seconds'] for v in a]);stats.append(dict(variant=name,samples=len(a),mean_ms=float(times.mean()*1000),median_ms=float(np.median(times)*1000),p95_ms=float(np.quantile(times,.95)*1000),recall=float(np.mean([v['recall'] for v in a])),eventlab_wait_ms=float(np.mean([v['eventlab_wait_seconds'] for v in a])*1000)))
 lat[fn]=stats
result={'selected':rows,'prototype_latency':lat,'hardware_latency':False};(p/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
