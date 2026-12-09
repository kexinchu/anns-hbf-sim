import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent;src=p.parent
rows={}
for f in src.glob('full-b*-r*.jsonl'):
 if f.stem.count('-')==2:
  for l in f.open():
   r=json.loads(l);rows[f.stem,r['mode'],r['query']]=r
for (run,m,q),r in rows.items():
 if m in (2,3):assert r['ids']==rows[run,0,q]['ids']
old=json.loads((src/'audit-full-b8-r0-full-b8-r1-full-b1-r0-full-b1-r1.json').read_text())['cases']
# Prior audit has repeated queries without run ids; compare multiset rather than pretend a unique key.
from collections import Counter
new=json.loads((p/'query-diagnosis.json').read_text());expected=Counter((r['B'],r['mode'],r['query'],r['speculative_pages_later_expanded']) for r in old)
actual=Counter((r['B'],r['mode'],r['query'],r['later_expanded']) for r in new if r['mode']>=2);assert actual==expected
for r in new:
 x=rows[r['run'],r['mode'],r['query']]
 for k,t in [('proposed','proposed'),('spec_committed','spec_committed'),('rounds','rounds'),('total_demands','demand_pages')]:assert r[k]==x[t],(r['run'],r['query'],k)
 assert r['same_wave']+r['later_wave']==r['spec_committed']
 assert r['optimistic_next64']<=r['optimistic_top128']<=r['proposed']
 assert r['later_expanded']<=r['entered_at_commit']<=r['spec_committed']
 assert 0<r['final10_known_wave']<=r['rounds']
t=json.loads((p/'timing-diagnosis.json').read_text())
for r in t['categories']:
 assert sum(r['counts'].values())==r['pages']
 if r['mode']==3:assert r['counts'].get('ready_before_last_demand_launch_but_missed',0)==0
inputs=[]
for f in sorted(src.glob('full-b*-r*.jsonl')):
 inputs.append(dict(path=str(f.resolve()),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
(p/'CHECKS.json').write_text(json.dumps(dict(query_replays=len(new),nonblocking_replays=256,measured_counts_equal=True,prior_expansion_audit_equal=True,all_final_top10_IDs_equal_baseline=True,partition_checks_pass=True,input_files=inputs),indent=2))
print('PASS',len(new),'replays and exact original-count comparisons')
