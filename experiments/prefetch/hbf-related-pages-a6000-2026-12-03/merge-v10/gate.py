import json, statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
old=Path('/dev/shm/hbf-simulator-v9-20261204')
read=lambda f:[json.loads(l) for l in f.open()]
ref={(r['query'],r['k']):r for r in read(old/'native_all.jsonl') if r['rep']==0}
rows=read(p/'native_all.jsonl')
assert len(rows)==600
for r in rows:
 a=ref[r['query'],r['k']]
 for f in ['ids','recall','pages','demand_pages','rounds','steps']:
  assert r[f]==a[f],(r['query'],r['k'],f)
 if r['rep']==0:
  assert len(r['waves'])==len(a['waves'])
  assert all(sorted(x)==sorted(y) for x,y in zip(r['waves'],a['waves'])),('wave mismatch',r['query'],r['k'])
base=read(p/'baseline.jsonl');timed=[r for r in base if r['rep']>0]
assert st.mean(r['wall_us'] for r in timed)<2000
assert st.mean(r['recall'] for r in timed)>=.95
b=read(p/'merge_bench.jsonl');faiss=sum(st.median(r['faiss_us']) for r in b);radix=sum(st.median(r['radix_us']) for r in b)
policy=dict(map(int,line.split()) for line in (p/'merge_policy.cfg').read_text().splitlines())
selected=0
for r in b:
 cap=256
 while cap<r['keys']:cap*=2
 selected+=st.median(r[['faiss_us','radix_us','hybrid_us'][policy[cap]]])
assert all(r['full128_equal_CPU'] for r in b)
assert json.loads((p/'merge_unit_audit.json').read_text())['all_exact_full128']
assert selected<faiss,'Reconsider primary merge choice on development evidence'
out=dict(all600_native_records_equal_v9=True,all200_wave_paths_equal_v9=True,
 baseline_mean_ms=st.mean(r['wall_us'] for r in timed)/1000,
 baseline_recall=st.mean(r['recall'] for r in timed),development_wave_cases=len(b),
 development_sum_median_faiss_us=faiss,development_sum_median_radix_us=radix,
 development_sum_median_selected_us=selected,chosen_merge='size_based_exact_policy',kernel_unit_cases=27)
(p/'gate.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
