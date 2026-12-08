from pathlib import Path
import json,collections
p=Path(__file__).resolve().parent;names=['full-b8-r0','full-b8-r1','full-b1-r0','full-b1-r1'];modes=(0,6,8,9,10)
a=json.loads((p/('audit-'+'-'.join(names)+'.json')).read_text());assert a['CPU_replay_pass'] and len(a['cases'])==640
assert collections.Counter((r['B'],r['mode']) for r in a['cases'])=={(B,m):64 for B in (1,8) for m in modes}
e=json.loads((p/('events-'+'-'.join(names)+'.json')).read_text());assert len(e)==20 and all(r['causality_and_conservation_pass'] for r in e)
g=[json.loads(l) for l in (p/'guard.jsonl').open()];assert g and all(not r['foreign'] for r in g)
s=json.loads((p/'summary.json').read_text())['summary'];assert len(s)==10 and all(r['recall']>=.95 for r in s.values())
assert all(json.loads((p/'SAME_MODEL_AND_DATA.json').read_text()).values())
for name in ['smoke','smoke-b8','stress-late','stress-frames','stress-expiry','stress-b8frames']:
 assert json.loads((p/('audit-'+name+'.json')).read_text())['CPU_replay_pass']
 assert all(r['causality_and_conservation_pass'] for r in json.loads((p/('events-'+name+'.json')).read_text()))
for B in (1,8):
 for m in (8,10):assert 0<s[f'B{B}_m{m}']['notifications']<s[f'B{B}_m{m}']['signals']
for m in (9,10):assert s[f'B1_m{m}']['fair_grants']==0 and s[f'B8_m{m}']['fair_grants']>0
(p/'FINAL_ACCEPTANCE.json').write_text(json.dumps({'formal_CPU_replays':640,'exact_baseline_path_comparisons':512,'formal_event_ledgers':20,'GPU_guard_samples':len(g),'GPU_guard_clean':True,'matched_physical_models_and_data':True,'all_mean_recall_ge_95':True,'empty_notifications_suppressed':True,'B1_admission_negative_control_has_zero_grants':True,'B8_admission_exercised':True,'scope':'32 historical queries x2 repetitions x5 modes x B1/B8; simulated HBF and measured A6000 GPU service'},indent=2))
print('FINAL ACCEPTANCE PASSED')
