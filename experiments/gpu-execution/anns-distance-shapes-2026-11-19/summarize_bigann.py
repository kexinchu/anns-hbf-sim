import json,numpy as np
from pathlib import Path
P=Path('/dev/shm/kec23008-anns-distance-shapes-20261119')
d=json.loads((P/'bigann-main-v2/results.json').read_text());assert d['complete']
rows=[]
for r in d['rows']:
 if r['scope']=='resident_fixed_batch_graph':
  rows.append(dict(batch=r['batch'],method=r['variant'],graph_us=float(np.mean(r['graph_gpu_span_ms']))*1000,touched_us=float(np.mean(r['graph_after_32MiB_touch_ms']))*1000,distance_us=float(np.mean(r['distance_graph_span_ms']))*1000,selection_us=float(np.mean(r['selection_graph_span_ms']))*1000,score_bytes=r['score_bytes'],raw_vector_bandwidth_crossover_GBps=r['batch']*20000*128/(float(np.mean(r['graph_gpu_span_ms']))*1e6)))
host=[]
for B in [1,8,32,128]:
 methods=sorted({r['variant'] for r in d['rows'] if r['batch']==B and r['scope'].startswith('host_')})
 for m in methods:
  rr=[r for r in d['rows'] if r['batch']==B and r['variant']==m and r['scope'].startswith('host_')];tt=np.concatenate([r['batch_wall_ms'] for r in rr])
  assert len(rr)==3 and all(r['exact_top10_agreement'] for r in rr)
  host.append(dict(batch=B,method=m,wall_ms=float(tt.mean()),p99_batch_ms=float(np.quantile(tt,.99)),repetitions=3,confirmed_queries_each=896))
out=dict(resident=rows,host=host,scope='Resident graph: first confirmation batch per B, five replay samples; touches are cache perturbation outside graph. Host: all896 heldout x3, selected dedicated and three BLAS methods. Timing perturbation diagnostics separate.',diagnostics=d['diagnostics'])
(P/'bigann-main-v2/summary.json').write_text(json.dumps(out,indent=2))
for B in [1,8,32,128]:
 print('B',B)
 for r in rows:
  if r['batch']==B:print(r['method'],'graph_us',round(r['graph_us'],3),'touch',round(r['touched_us'],3),'distance',round(r['distance_us'],3),'selection',round(r['selection_us'],3))
u=json.loads((P/'bigann-union/results.json').read_text());assert u['complete'];uu=[]
for g in u['graphs']:
 B=g['batch'];rr=[r for r in u['rows'] if r['batch']==B];tt=[r['wall_ms'] for r in rr]
 uu.append(dict(batch=B,graph_us=float(np.mean(g['graph_gpu_span_ms']))*1000,ordinary_wall_ms=float(np.mean(tt)),mean_union_candidates=float(np.mean([r['union_candidates'] for r in rr])),mean_extra_pairs=float(np.mean([r['dense_pairs']-r['useful_pairs'] for r in rr])),mean_score_bytes=float(np.mean([r['score_bytes'] for r in rr])),confirmed_query_instances=sum(r['batch'] for r in rr),diagnostics=[r for r in u['diagnostics'] if r['batch']==B]))
(P/'bigann-union/summary.json').write_text(json.dumps(dict(rows=uu,scope=u['scope'],graph_scope=u['graph_scope']),indent=2))
for r in uu:print('UNION',r['batch'],r['graph_us'],r['ordinary_wall_ms'],r['mean_extra_pairs'])
