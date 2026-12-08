import json,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
out={};checks=[]
for d in sorted((p/'formal-main-v1').iterdir()):
 if not d.is_dir():continue
 rows=json.loads((d/'rows.json').read_text()); kind=d.name.rsplit('-',1)[0]
 ref=p/'quality-B56-4096' if kind=='B' else p/'quality4096-v1'/f'{kind}-FUNCTIONAL'
 for r in rows:
  a=np.load(d/f"answers_r{r['repeat']}_q{r['lo']}.npz"); b=np.load(ref/f"answers_r0_q{r['lo']}.npz")
  checks.append({"case":d.name,"rep":r['repeat'],"lo":r['lo'],"ids":bool(np.array_equal(a['ids'],b['ids'])),"candidates":bool(np.array_equal(a['candidates'],b['candidates'])),"distances":bool(np.array_equal(a['distances'],b['distances']))})
  assert all(checks[-1][k] for k in ('ids','candidates','distances')),checks[-1]
 def stats(rr):
  return dict(windows=len(rr),recall=np.mean([r['recall_mean'] for r in rr]),gpu_ms=np.mean([r['gpu_event_envelopes_ms'] for r in rr]),logical_ms=np.mean([r['logical_window_ps']/1e9 for r in rr]),model_increment_ms=np.mean([r['logical_window_ps']/1e9-r['gpu_event_envelopes_ms'] for r in rr]),harness_ms=np.mean([r['harness_wall_ms'] for r in rr]),h2d_ms=np.mean([r['functional_h2d_gpu_event_ms'] for r in rr]),d2h_ms=np.mean([r['feedback_transport_gpu_event_ms'] for r in rr]),delivery_bytes=np.mean([r['model_window_counters']['delivery_bytes'] for r in rr]),max_budget_bytes=max(r['memory']['logical_including_receiver_and_host_directory'] for r in rr))
 out[d.name]={"all":stats(rows),"cold":stats([r for r in rows if r['lo']==4608]),"warm":stats([r for r in rows if r['lo']>4608]),"cache_rep0":[dict(lo=r['lo'],**r['payload_cache']) for r in rows if r['repeat']==0]}
(p/'formal-summary.json').write_text(json.dumps(out,indent=2));(p/'formal-output-equivalence.json').write_text(json.dumps(dict(pass_all=True,batches=len(checks),queries=len(checks)*32,checks=checks),indent=2))
for k,v in out.items():print(k,json.dumps(v['all']))
