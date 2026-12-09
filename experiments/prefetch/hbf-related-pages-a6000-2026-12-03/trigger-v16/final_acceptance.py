import json,collections,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
names=['full-b8-r0','full-b8-r1','full-b1-r0','full-b1-r1']
a=json.loads((p/('audit-'+'-'.join(names)+'.json')).read_text())
assert a['CPU_replay_pass'] and len(a['cases'])==512
counts=collections.Counter((r['B'],r['mode']) for r in a['cases'])
assert counts=={(b,m):64 for b in (1,8) for m in (0,3,4,5)}
e=json.loads((p/('events-'+'-'.join(names)+'.json')).read_text())
assert len(e)==16 and all(x['causality_and_conservation_pass'] for x in e)
g=[json.loads(x) for x in (p/'guard.jsonl').open()]
assert g and all(not x['foreign'] for x in g)
s=json.loads((p/'summary.json').read_text());assert len(s)==8 and all(x['recall']>=.95 for x in s)
model=json.loads((p/'SAME_MODEL_AND_DATA.json').read_text())
assert all(v is True for k,v in model.items() if k!='previous_physical_queue_per_stack')
assert (p/'REPORT.md').exists()
(p/'FINAL_ACCEPTANCE.json').write_text(json.dumps(dict(CPU_replays=512,event_ledgers=16,GPU_guard_samples=len(g),GPU_guard_clean=True,all_groups_recall_ge_95=True,matched_model_and_data=True,baseline_paths_checked_by_analyze=True,scope='Historical32 queries x2 repeats x4 modes x2 batch sizes; event ledgers cover first burst only; no GPU full128 frontier export'),indent=2))
print('FINAL ACCEPTANCE PASSED')
