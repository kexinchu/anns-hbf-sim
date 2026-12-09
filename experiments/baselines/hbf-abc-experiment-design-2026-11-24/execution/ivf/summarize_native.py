import json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;out={};checks=[]
for mode in ('L3','P3'):
 d=p/'native-formal-v1'/mode;rows=json.loads((d/'rows.json').read_text())
 for r in rows:
  a=np.load(d/f"answers_r{r['repeat']}_q{r['lo']}.npz");b=np.load(p/'native-quality4096'/f"answers_r0_q{r['lo']}.npz")
  assert ((a['candidates']>=0)&(a['candidates']<10004480)).all();assert all(len(set(x))==2048 for x in a['candidates']);ck={k:bool(np.array_equal(a[k],b[k])) for k in ('ids','distances','candidates')};ck['candidate_sets']=all(set(x)==set(y) for x,y in zip(a['candidates'],b['candidates']));ck['differing_candidate_set_queries']=sum(set(x)!=set(y) for x,y in zip(a['candidates'],b['candidates']));assert ck['ids'] and ck['distances'],(mode,r['lo'],ck);checks.append(dict(mode=mode,rep=r['repeat'],lo=r['lo'],**ck))
 out[mode]=dict(windows=len(rows),recall=np.mean([r['recall_mean'] for r in rows]),gpu_ms=np.mean([r['gpu_event_envelopes_ms'] for r in rows]),model_increment_ms=np.mean([r['logical_window_ps']/1e9-r['gpu_event_envelopes_ms'] for r in rows]),max_budget_bytes=max(r['logical_memory_peak'] for r in rows),raw_bytes_per_window=rows[0]['raw_requested_bytes'])
(p/'native-formal-summary.json').write_text(json.dumps(dict(summary=out,equality_checks=checks),indent=2));print(json.dumps(out,indent=2))
