import json,itertools
from pathlib import Path
p=Path(__file__).resolve().parent
counts=dict(rows=0,profiled_trajectories=0,ids_equal=True,round_page_sets_equal=True)
with (p/'serial_control_first/runs.jsonl').open() as a,(p/'runs.jsonl').open() as b:
 for la,lb in itertools.zip_longest(a,b):
  assert la is not None and lb is not None
  x,y=json.loads(la),json.loads(lb)
  for f in ['tile','beam','width','extra','rule','query','rep','ids','recall','pages']:assert x[f]==y[f],(f,x,y)
  assert len(x['rounds'])==len(y['rounds'])
  if x['rep']==0:
   assert [set(r['pages']) for r in x['rounds']]==[set(r['pages']) for r in y['rounds']]
   counts['profiled_trajectories']+=1
  counts['rows']+=1
(p/'control_optimization_audit.json').write_text(json.dumps(counts,indent=2));print(counts)
