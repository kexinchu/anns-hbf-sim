import json,hashlib
from pathlib import Path
import model
P=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (P/'traces.jsonl').read_text().splitlines()]
key=lambda r:(r['width'],r['extra'],r['rule'],r['query'])
assert len(rows)==len({key(r) for r in rows})==576
for r in rows:
 pages=[p for rr in r['rounds'] for p in rr['pages']]
 assert len(pages)==len(set(pages))==r['page_count']
 assert all(0<=p<3333334 for p in pages)
 assert len(r['ids'])==len(set(r['ids']))==10
 assert r['cpu_control_us']>=0
 assert r['query'] in (range(32,48) if r['split']=='tune' else range(48,80))
d={key(r):r for r in rows};matched=0
for r in map(json.loads,(P/'initial_partial_traces.jsonl').read_text().splitlines()):
 s=d[key(r)];assert r['ids']==s['ids'];assert [x['pages'] for x in r['rounds']]==[x['pages'] for x in s['rounds']];matched+=1
g=json.loads((P/'gpu_validation.json').read_text());assert len(g['cases'])==24
assert all(r['same_ids'] and r['same_pages'] for r in g['cases'])
b=json.loads((P/'full_compute.json').read_text());assert len(b)==13 and all(r['top256_correct'] and r['graph_us']>0 for r in b)
guards=list(map(json.loads,(P/'gpu_guard.jsonl').read_text().splitlines()));assert all(not r['foreign'] for r in guards)
r=dict(rounds=[dict(pages=[0,1,2,3])],cpu_control_us=0)
fake=[dict(pages=1,graph_us=10,bridge_us=0),dict(pages=4,graph_us=10,bridge_us=0)]
a=model.run(r,fake,1,False);c=model.run(r,fake,1,True)
assert abs(a['device_scenario_ms']-(4*(20+4096/3e6+10))/1000)<1e-9
assert abs(c['device_scenario_ms']-(4*(20+4096/3e6)+10)/1000)<1e-9
assert model.run(r,fake,4,True)==model.run(r,fake,4,False)
result=dict(model_checks=model.checks(),rows=576,unique_cold_page_traces=True,old_new_functional_matches=matched,gpu_closed_loop_cases=24,gpu_score_calls=g['score_calls'],max_abs_score_error=g['max_abs_score_error'],gpu_ids_and_paths_match=True,gpu_contention_checks=len(guards),two_buffer_timeline=True,no_single_tile_overlap=True,calibrated_HBF=False)
result['sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.iterdir() if f.suffix in ['.py','.jsonl']}
(P/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
