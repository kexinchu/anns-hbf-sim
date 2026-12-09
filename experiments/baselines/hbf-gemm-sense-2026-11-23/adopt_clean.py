import socket,json,shutil
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;C=P/'clean_gpu';R=P/'copy_repair';A=P/'invalid_contended'
assert json.loads((C/'complete.json').read_text())['complete']
assert json.loads((C/'monitor_audit.json').read_text())['passed']
assert json.loads((R/'complete.json').read_text())['complete']
assert json.loads((R/'audit.json').read_text())['passed']
for route in (C/'traces').glob('routes*.npy'):assert np.array_equal(np.load(route),np.load(P/'traces'/route.name))
for meta in (C/'traces').glob('B*.json'):assert json.loads(meta.read_text())==json.loads((P/'traces'/meta.name).read_text())
A.mkdir(exist_ok=False);(A/'traces').mkdir()
for n in ['gpu_rows.json','protocol.json','gpu_monitor.json','gpu_complete.json','page_trace_summary.json','plan_landing.json']:
 shutil.copy2(P/n,A/n)
for file in P.glob('model_*.json'):shutil.copy2(file,A/file.name)
for n in ['gpu_rows.json','protocol.json','gpu_monitor.json']:shutil.copy2(C/n,P/n)
for f in (C/'answers').glob('*.npy'):shutil.copy2(f,P/'answers'/f.name)
for f in R.glob('plan_B*.json'):
 shutil.copy2(P/'traces'/f.name,A/'traces'/f.name);shutil.copy2(f,P/'traces'/f.name)
plans=json.loads((P/'page_trace_summary.json').read_text())
plans=[json.loads((P/f"traces/plan_B{x['B']}_{x['start']}.json").read_text()) for x in plans]
(P/'page_trace_summary.json').write_text(json.dumps(plans));shutil.copy2(R/'plan_landing.json',P/'plan_landing.json')
(P/'gpu_complete.json').write_text(json.dumps(dict(complete=True,rows=762,trace_batches=127,clean_gpu='clean_gpu/complete.json',clean_copy_repair='copy_repair/complete.json',invalid_original='invalid_contended',routes_identical=True,groups_identical=True)))
print('ADOPTED CLEAN TIMINGS',flush=True)
