import sqlite3,json,collections
import numpy as np
from pathlib import Path
out={}
for label,path in [('prior_witness','/dev/shm/kec23008-hbf-nsys/reports/batch_graph.sqlite'),('native','baseline_batch.sqlite'),('small','small_batch.sqlite')]:
 c=sqlite3.connect(path);c.row_factory=sqlite3.Row;c.execute('pragma temp_store=MEMORY');names=dict(c.execute('select id,value from StringIds'))
 records=[dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL order by start')]
 bycor=collections.defaultdict(list)
 for r in records:r['name']=names[r['demangledName']];bycor[r['correlationId']].append(r)
 pairs=[]
 for cor,rr in bycor.items():
  search=next((r for r in rr if 'multi_cta_search::search_kernel' in r['name']),None)
  select=next((r for r in rr if 'kern_topk_cta_11' in r['name'] or 'small_topk' in r['name']),None)
  if not(search and select):continue
  overlaps=[r for r in records if r['correlationId']!=cor and 'search_kernel' in r['name'] and r['start']<select['end'] and r['end']>select['start']]
  pairs.append(dict(correlation=cor,search_end_ns=search['end'],select_start_ns=select['start'],select_end_ns=select['end'],gap_us=max(0,select['start']-search['end'])/1000,select_us=(select['end']-select['start'])/1000,select_overlaps_other_search=bool(overlaps),threads=select['blockX'],registers=select['registersPerThread'],shared_bytes=select['staticSharedMemory']+select['dynamicSharedMemory']))
 summary={k:dict(p50=float(np.median([r[k] for r in pairs])),p99=float(np.percentile([r[k] for r in pairs],99)),mean=float(np.mean([r[k] for r in pairs]))) for k in ['gap_us','select_us']}
 out[label]=dict(pairs=pairs,summary=summary,overlap_fraction=float(np.mean([r['select_overlaps_other_search'] for r in pairs])))
 print(label,summary,'overlap',out[label]['overlap_fraction'],'resources', {k:pairs[0][k] for k in ['threads','registers','shared_bytes']})
Path('trace_comparison.json').write_text(json.dumps(out,indent=2))
