"""Exact cold-frontier repair versus breakage, ignoring residency to isolate grouping."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
def paid(trace,pages):
 result=[];senses=0
 for query in trace:
  seen=set()
  for wave in query:
   demand={int(pages[v]) for v in wave}
   cold=demand-seen
   result.append(bool(cold));senses+=len(cold)
   seen.update(demand)
 return np.array(result),senses
maps={name:np.fromfile(R/(name+'.bin'),dtype='<u4') for name in ['objective_long_0','objective_long_5000000','objective_block_layout_2000000','objective_robust_layout_1000000','objective_supported_layout_1000000']}
out={}
for split in ['train4096','validation']:
 trace=json.loads((S/(split+'_io_trace.json')).read_text())
 original,original_senses=paid(trace,maps['objective_long_0'])
 out[split]={'queries':len(trace),'baseline_paid':int(original.sum()),'baseline_senses':original_senses}
 for name,pages in maps.items():
  if name=='objective_long_0':continue
  now,senses=paid(trace,pages)
  out[split][name]={'paid':int(now.sum()),'senses':senses,'repaired':int((original&~now).sum()),'broken':int((~original&now).sum())}
 print(split,out[split],flush=True)
(R/'objective_generalization.json').write_text(json.dumps(out,indent=2))
