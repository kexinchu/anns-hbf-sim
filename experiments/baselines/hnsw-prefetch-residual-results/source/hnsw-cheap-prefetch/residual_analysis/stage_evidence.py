"""Copy this remote residual-study evidence into an uncompressed staging tree."""
from pathlib import Path
import shutil,json,hashlib,socket,datetime
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
R=Path(__file__).resolve().parent.parent;ST=R/'residual_evidence_stage';ST.mkdir(exist_ok=True)
manifest=[]
def copy(src,rel):
 if not src.is_file():return
 dest=ST/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
 manifest.append({'path':str(rel),'source':str(src),'bytes':src.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
def tree(src,rel,allow=lambda p:True):
 for p in sorted(src.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and allow(p):copy(p,rel/p.relative_to(src))
# Current executable code and its data/model provenance, not old local-run results.
source_names=['budget.py','surrogates.py','build_traces.py','prepare_codes.py','pq_residual_calibration.py','fit_query_calibration.py','precompute_scores.py','export_gated_exact.py','remote_experiment.py','scenario_simulator.py','remote_oracle_controls.py','remote_oracle_simulator.py','twophase_remote_experiment.py','twophase_scenario_simulator.py','reserve_confirmation.py']
for p in R.iterdir():
 if p.suffix in ['.py','.cu'] and (p.name in source_names or p.name.startswith(('candidate_','ordinary_expanded','gpu_','test_candidate','test_remote','test_distance'))):copy(p,Path('source/hnsw-cheap-prefetch')/p.name)
copy(R.parent/'hnsw-prefetch/oracle_policies.py',Path('source/hnsw-prefetch/oracle_policies.py'))
for p in (R/'residual_analysis').iterdir():
 if p.suffix=='.py':copy(p,Path('source/hnsw-cheap-prefetch/residual_analysis')/p.name)
for prefix in ['ordinary_expanded','candidate_']:
 for p in R.glob(prefix+'*'):
  if p.is_file() and p.suffix in ['.json','.log']:copy(p,Path('validation')/p.name)
  elif p.is_dir() and p.name.endswith('_rows'):tree(p,Path('validation')/p.name)
# Exploratory factor rows are explicitly separate from the sealed confirmation rows.
for p in (R/'residual_analysis').iterdir():
 if p.name.startswith('confirmation'):continue
 if p.is_file() and p.suffix in ['.json','.md','.log']:copy(p,Path('factors')/p.name)
 elif p.is_dir() and p.name.startswith('factor_rows'):tree(p,Path('factors')/p.name)
for p in R.glob('gpu*profile*.json'):copy(p,Path('measurements/profiles')/p.name)
tree(R/'gpu_measurements',Path('measurements/raw'),lambda p:'inputs' not in p.relative_to(R/'gpu_measurements').parts and p.suffix in ['.csv','.json','.log','.npz','.bin'])
for p in R.glob('*.md'):
 if p.name in ['FINAL_INDEPENDENT_CAUSAL_AUDIT.md','CONDITIONAL_ORACLE_DESIGN_AUDIT.md','REALIZABLE_CANDIDATE_REVIEW.md']:copy(p,Path('audits')/p.name)
for p in R.glob('remote*test*.log'):copy(p,Path('audits')/p.name)
for name in ['code_metadata.json','query_calibration_metadata.json','trace_metadata.json','remote_run_manifest.json','remote_frozen_selection.json','remote_oracle_budget_frozen.json','remote_pipeline_status.json','confirmation527_reservation.json']:
 copy(R/name,Path('manifests')/name)
for name in ['codes_pq8.npy','centroids_pq8.npy','residual_energy_pq8.npy','query_calibration_pq8.npy','code_training_ids.npy','gorder_train_hot_order.npy','porder_train_hot_order.npy']:
 copy(R/name,Path('model_assets')/name)
for p in R.glob('confirmation527_*'):
 if p.is_file():copy(p,Path('confirmation/assets')/p.name)
for p in (R/'residual_analysis').glob('confirmation*'):
 if p.is_file():
  if p.name=='confirmation527_results.json':
   try:
    if not json.loads(p.read_text()).get('complete',False):continue
   except json.JSONDecodeError:continue
  copy(p,Path('confirmation')/p.name)
invalid=R/'invalid_candidate_twophase_cached_exact'
for name in ['INVALID_REASON.json','candidate_twophase_tuning.log','candidate_twophase_tuning.py']:copy(invalid/name,Path('invalid_configuration_record')/name)
(ST/'README_STAGE.md').write_text('Uncompressed evidence staging tree for the remote HNSW prefetch residual study. No old local experimental results are included. validation/ contains tuning evidence; factors/ contains exploratory existing-fresh diagnostics; confirmation/ contains the reserved527 assets and completed results only. GPU timings are measurements; HBF latency remains event replay. External SIFT base/index/layout inputs are not duplicated here; original remote input paths and trace/code hashes are recorded in manifests and source. Final root report will be added before packaging.\n')
(ST/'STAGE_MANIFEST.json').write_text(json.dumps({'host':socket.gethostname(),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'STAGED_NOT_FINAL_PACKAGE','root_report_pending':True,'files':manifest,'total_bytes':sum(x['bytes'] for x in manifest)},indent=2))
print('STAGED',len(manifest),sum(x['bytes'] for x in manifest),ST)
