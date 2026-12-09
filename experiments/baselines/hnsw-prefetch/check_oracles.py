import json
from pathlib import Path
p=Path(__file__).resolve().parent
for file in ['oracle_holdout.json','oracle_twohop_holdout.json']:
 d=json.loads((p/file).read_text())
 for name,r in d.items():
  lb=r['lower_bound']
  for kind,x in r.items():
   if kind=='lower_bound':continue
   rows=x['rows'];assert len(rows)==len(lb)==1024
   assert all(y['time_us']+1e-9>=z['lower_bound_us'] for y,z in zip(rows,lb))
   assert all(y['drain_time_us']>=y['time_us'] for y in rows)
   assert all(y['senses']>=z['unique_pages'] for y,z in zip(rows,lb))
   assert all(y['output_bytes']==4096*y['page_outputs'] for y in rows)
   print(file,name,kind,'passed',x['summary']['time_us'])
