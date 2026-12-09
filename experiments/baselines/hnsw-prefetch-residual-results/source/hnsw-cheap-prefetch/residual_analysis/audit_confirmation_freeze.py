"""Read-only evidence checks; does not score, simulate, or select any query."""
from pathlib import Path
import json,hashlib,socket,datetime,sys
import numpy as np
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
R=Path(__file__).resolve().parent.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=json.loads((R/'candidate_final_frozen.json').read_text());checks={}
for k in ['module','simulator']:
 p=Path(f[k+'_path']);checks[k]={'path':str(p),'expected':f[k+'_sha256'],'actual':sha(p)};assert checks[k]['expected']==checks[k]['actual']
for pp,expected in {f['profile']:f['profile_sha256'],**f['additional_profiles']}.items():
 checks[pp]={'expected':expected,'actual':sha(pp)};assert checks[pp]['expected']==checks[pp]['actual']
meta=json.loads((R/'confirmation527_trace_metadata.json').read_text());assert meta['freeze_sha256']==sha(R/'candidate_final_frozen.json')
res=json.loads((R/'confirmation527_reservation.json').read_text())
assert sha(R/'confirmation527_query_ids.npy')==res['query_ids_sha256'];assert sha(R/'confirmation527_queries.npy')==res['queries_sha256']
with np.load(R/'confirmation527_pq8t_scores.npz') as z:
 score_checks={'frontier_all_finite':bool(np.isfinite(z['frontier_scores']).all()),'queue_all_finite':bool(np.isfinite(z['queue_scores']).all()),'ids_equal_reservation':bool(np.array_equal(z['query_ids'],np.load(R/'confirmation527_query_ids.npy')))}
assert all(score_checks.values())
profile=json.loads((R/'gpu_candidate_no_gate_profile.json').read_text());parity=profile['candidate_no_gate_measurement'];assert parity['stable_frontier_top2_mismatches']==0
for p,expected in parity['measurement_source_sha256'].items():assert sha(R/p)==expected,(p,'measurement provenance changed')
ledgers={}
for l,rec in f['selections'].items():
 ledgers[l]={}
 for label in ['ordinary','candidate']:
  r=json.loads(Path(rec[label]['rows_file']).read_text());led=r['ledger'];assert led['pool_bytes']==16*1024*1024 and led['accounted_bytes']<=led['pool_bytes'];ledgers[l][label]=led
 checks['config_'+l]={'candidate_no_gate':rec['candidate']['spec']['no_gate'],'pre_queue_k':rec['candidate']['spec']['pre_queue_k'],'window':rec['candidate']['spec']['budget']}
source_names=['residual_analysis/prepare_confirmation.py','residual_analysis/run_confirmation.py','candidate_twophase_experiment.py','twophase_scenario_simulator.py','remote_oracle_controls.py','remote_oracle_simulator.py']
report={'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':socket.gethostname(),'phase':sys.argv[1] if len(sys.argv)>1 else 'during','checks':checks,'score_domain':score_checks,'ledgers':ledgers,'source_hashes':{n:sha(R/n) for n in source_names},'freeze_sha256':sha(R/'candidate_final_frozen.json'),'native_frontier_top2_parity_validation_waves':parity['validation_waves'],'native_frontier_top2_mismatches':0,'notes':['No replay, scoring, or selection run by this audit.','Native kernel uses isfinite output sentinel; current confirmation and validation score domain is finite. The synthetic infinity policy test is not a native parity claim.','Run script records hashes but does not enforce frozen source hashes; this independent audit enforces them.']}
out=R/'residual_analysis'/('confirmation_freeze_audit_'+report['phase']+'.json');out.write_text(json.dumps(report,indent=2));print(out);print('ALL CHECKS PASS')
