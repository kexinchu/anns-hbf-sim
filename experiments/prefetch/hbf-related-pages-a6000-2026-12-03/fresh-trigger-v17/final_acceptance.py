from pathlib import Path
import json,collections
p=Path(__file__).resolve().parent;names=['full-b8-r0','full-b8-r1','full-b1-r0','full-b1-r1']
a=json.loads((p/('audit-'+'-'.join(names)+'.json')).read_text());assert a['CPU_replay_pass'] and len(a['cases'])==512
assert collections.Counter((x['B'],x['mode']) for x in a['cases'])=={(b,m):64 for b in (1,8) for m in (0,3,6,7)}
e=json.loads((p/('events-'+'-'.join(names)+'.json')).read_text());assert len(e)==16 and all(x['causality_and_conservation_pass'] for x in e)
g=[json.loads(l) for l in (p/'guard.jsonl').open()];assert g and all(not x['foreign'] for x in g)
s=json.loads((p/'summary.json').read_text())['summary'];assert len(s)==8 and all(x['recall']>=.95 for x in s.values())
assert all(json.loads((p/'SAME_MODEL_AND_DATA.json').read_text()).values())
for n in ['smoke','smoke-b8','stress-late','stress-frames','stress-expiry']:
 assert json.loads((p/f'audit-{n}.json').read_text())['CPU_replay_pass']
 assert all(x['causality_and_conservation_pass'] for x in json.loads((p/f'events-{n}.json').read_text()))
expiry=[json.loads(l) for l in (p/'stress-expiry.jsonl').open()];assert any(x['discarded']>0 for x in expiry),'unused prediction retirement not exercised'
assert (p/'POSTCHECKED').exists()
(p/'FINAL_ACCEPTANCE.json').write_text(json.dumps({'CPU_formal_search_replays':512,'baseline_exact_transport_path_comparisons':256,'formal_first_burst_event_ledgers':16,'GPU_guard_samples':len(g),'all_groups_recall_ge_95':True,'matched_model_and_data':True,'unused_prefetch_retirement_exercised':True,'scope':'32 historical queries x2 repetitions x4 modes x B1/B8; simulated HBF plus measured A6000 service; not deployment hardware latency'},indent=2))
print('FINAL ACCEPTANCE PASSED')
