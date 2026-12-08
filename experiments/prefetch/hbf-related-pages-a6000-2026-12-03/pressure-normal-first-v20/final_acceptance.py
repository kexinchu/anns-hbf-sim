from pathlib import Path
import json,collections
p=Path(__file__).resolve().parent
names=[f'full-b{B}-r{r}-p{rule}' for B in (8,1) for r in (0,1) for rule in ((0,1) if r==0 else (1,0))]
a=json.loads((p/('audit-'+'-'.join(names)+'.json')).read_text());assert a['CPU_replay_pass'] and len(a['cases'])==768
e=json.loads((p/('events-'+'-'.join(names)+'.json')).read_text());assert len(e)==432 and all(x['causality_and_conservation_pass'] for x in e)
s=json.loads((p/'summary.json').read_text());assert s['full_searches']==s['resource_paths']==768 and s['exact_path_comparisons']==640
assert all(x['recall']>=.95 for x in s['summary'])
assert all(json.loads((p/'SAME_MODEL_AND_DATA.json').read_text()).values())
g=[json.loads(l) for l in (p/'guard.jsonl').open()];assert g and all(not x['foreign'] for x in g)
for name in ['smoke-b1-p0','smoke-b1-p1','smoke-b8-p0','smoke-b8-p1','stress-late','stress-frames','stress-expiry','stress-b8frames','stress-normal']:
 assert json.loads((p/f'audit-{name}.json').read_text())['CPU_replay_pass']
 assert all(x['causality_and_conservation_pass'] for x in json.loads((p/f'events-{name}.json').read_text()))
branches=json.loads((p/'STRESS_BRANCHES.json').read_text());assert branches['defer_snapshots'] and branches['fallback_snapshots']
(p/'FINAL_ACCEPTANCE.json').write_text(json.dumps(dict(full_searches=768,CPU_exact_replays=768,exact_six_condition_path_comparisons=640,physical_event_ledgers=432,resource_wait_paths=768,stress_branches=branches,all_recall_ge_95=True,GPU_guard_clean=True,GPU_guard_samples=len(g),same_GPU_binary_data_models_as_v18=True),indent=2))
print('FINAL ACCEPTANCE PASSED')
