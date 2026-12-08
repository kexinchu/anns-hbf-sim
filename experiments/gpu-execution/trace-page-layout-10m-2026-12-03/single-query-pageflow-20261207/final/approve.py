import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
a=json.loads((p/'gates_full.json').read_text());assert len(a)==192
by={(r['mode'],r['qi'],r['kernel']):r for r in a}
for mode in ['A','Ac','B','C']:
 for qi in range(8):
  rows=[by[(mode,qi,k)] for k in ['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc']]
  assert all(r['pass_'] for r in rows)
  assert len({r['recall'] for r in rows})==1,(mode,qi,rows)
  assert len({tuple(r['answers']) for r in rows})==1,(mode,qi,'answers')
for qi in range(8):assert len({r['recall'] for r in a if r['qi']==qi})==1
record=dict(pass_=True,cases=192,per_query_recall_and_answers_equal_across_paths=True,mean_recall=sum(r['recall'] for r in a)/192,scope='eight existing queries; common FP16-input FP32-accumulator final rescore',gate_sha256=hashlib.sha256((p/'gates_full.json').read_bytes()).hexdigest())
(p/'gate_approval.json').write_text(json.dumps(record,indent=2));print(record)
