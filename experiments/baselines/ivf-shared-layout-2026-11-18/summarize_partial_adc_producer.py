"""Complete-only remote producer diagnostic; no quality/config selection."""
import hashlib,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
D=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6/partial_adc64_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((D/'complete.json').read_text());assert c['complete']
assert sha(D/'rows.jsonl')==c['rows_sha256']
rows=[json.loads(x) for x in (D/'rows.jsonl').read_text().splitlines()]
qids=json.loads((D/'manifest.json').read_text())['query_ids']
assert len(rows)==1728 and len(qids)==64
summary={}
for depth in (4,6,8):
 for r in (20000,50000,100000):
  subset=[x for x in rows if x['depth']==depth and x['r']==r]
  assert len(subset)==192
  grouped=[[x for x in subset if x['qid']==q] for q in qids]
  assert all(len(g)==3 and {x['repeat'] for x in g}=={0,1,2} for g in grouped)
  med=np.array([np.median([x['wall_ms'] for x in g])*1000 for g in grouped])
  entry=dict(mean_query_median_wall_us=float(med.mean()),sample_p95_query_median_wall_us=float(np.quantile(med,.95)),
   all_pass_mean_wall_us=float(np.mean([x['wall_ms'] for x in subset])*1000))
  for k in ('setup_lut_ms','adc_ms','selection_ms'):
   entry['mean_'+k.replace('_ms','_us')]=float(np.mean([x[k] for x in subset])*1000)
  summary[f'd{depth}_r{r}']=entry
out=D/'producer_summary.json';assert not out.exists()
out.write_text(json.dumps(dict(complete=True,producer_complete_sha256=sha(D/'complete.json'),
 source_sha256=sha(Path(__file__)),query_units=64,summary=summary,
 scope='Producer-only; all passes preserved; separate event diagnostics, no quality or E2E claim; controlled256MiB buffer writes not proof of DRAM-cold traffic.'),indent=2))
print(out.read_text())
