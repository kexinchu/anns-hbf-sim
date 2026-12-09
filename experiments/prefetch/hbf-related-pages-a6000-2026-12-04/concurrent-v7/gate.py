import json
from pathlib import Path
P=Path(__file__).resolve().parent
rows=json.loads((P/'baseline/per_query.json').read_text());summary=json.loads((P/'baseline/summary.json').read_text());s=next(r for r in summary if r['tile']==0)
assert s['queries']==40 and s['recall']>=.95
assert s['wall_us']<2000,('baseline too slow',s)
refs={}
for l in Path('/dev/shm/hbf-graphnext-v6-20261203/native_v4_reference.jsonl').open():
 r=json.loads(l);refs[r['query']]=r
for r in rows:
 ref=refs[r['query']];assert r['ids']==ref['ids'] and r['pages']==ref['pages']
for l in (P/'baseline/traces.jsonl').open():
 w=json.loads(l);ref=refs[w['query']];wave=ref['rounds'][w['round']-1];assert set(w['pages'])==set(wave['pages'])
(P/'baseline_gate.json').write_text(json.dumps(dict(passed=True,whole_ms=s['wall_us']/1000,recall=s['recall'],mean_max_wave_pages=s['max_wave_pages'],host_syncs=s['host_syncs'],original_v4_answer_and_wave_sets_equal=True),indent=2));print((P/'baseline_gate.json').read_text())
