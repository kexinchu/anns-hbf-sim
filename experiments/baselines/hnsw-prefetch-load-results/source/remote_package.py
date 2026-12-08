"""Package current remote evidence only; large input/code/vector fixtures excluded."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote only')
import argparse,shutil,json,hashlib,tarfile
from pathlib import Path
R=Path(__file__).resolve().parent;B=R/'remote_evidence_bundle'
a=argparse.ArgumentParser();a.add_argument('--final',action='store_true');args=a.parse_args()
names=set('budget.py build_traces.py check_native_scores.py diagnose_gates.py diagnose_predictors.py export_gated_exact.py fit_query_calibration.py pq_residual_calibration.py precompute_scores.py prepare_codes.py surrogates.py scenario_simulator.py test_simulator.py test_distance_curve.py'.split())
for pattern in ('remote_*.py','gpu_*.py','*.cu','test_remote*.py','twophase*.py','exactqueue*.py'):
 names.update(p.name for p in R.glob(pattern))
for name in names:
 p=R/name
 if p.is_file():target=B/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
patterns=['remote_*.json','*_metadata.json','gpu_cost_profile_optimized_frozen.json','gpu_cost_profile_warp_frozen.json','exactqueue_archive_audit.json','twophase*.json','FINAL_INDEPENDENT_CAUSAL_AUDIT.md','EXACTQUEUE_VALIDATION_AUDIT.md','TWOPHASE_VALIDATION_DIAGNOSTIC.md','REMOTE_RESULTS.md','REMOTE_INTERPRETATION.md','GPU_MEASUREMENT_SCOPE.md','remote_latency_comparison.*','*_train_hot_order.json']
for pattern in patterns:
 for p in R.glob(pattern):
  if p.is_file():shutil.copy2(p,B/p.name)
for dirname,patterns in [('remote_rows',['*.json']),('gpu_measurements',['**/*.csv','**/*.json'])]:
 for pattern in patterns:
  for p in (R/dirname).glob(pattern):
   if p.is_file():t=B/p.relative_to(R);t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
for p in (R.parent/'hnsw-prefetch'/'oracle_policies.py',):
 t=B/'dependencies'/p.name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
(B/'BUNDLE_README.md').write_text(f'''# Current remote evidence
Host: {HOST}
Original directory: {R}
Only current remote experiment sources, manifests, raw per-query replay outputs and raw GPU timing CSVs are included. The superseded serial-top4 replay, former local measurements, vector/code fixtures and executable binaries are excluded. GPU raw CSVs include primitive measurements used to choose the final optimized profile; they are not separate end-to-end experiments.

Start with REMOTE_RESULTS.md, remote_final_analysis.json, remote_frozen_selection.json and gpu_cost_profile_optimized_frozen.json. The primary test uses 1024 independent queries. Post-freeze validation-only two-phase/exactqueue/cached-ready audits never alter that selection.

Exact reproduction needs the datasets, code assets and page maps retained at the original remote directory. They are deliberately not bundled. Main drivers: remote_pipeline.py (assets), remote_run_experiments.py plus remote_resume_with_ready_gate.py (recorded validation extension), remote_oracle_controls.py, remote_diagnostics.py and remote_report.py. The main remote experiment drivers enforce allowed-host checks. Main source/data hashes and command scope are in remote_run_manifest.json and trace/code metadata. The original baseline frozen result remains unchanged.
''')
if args.final:
 files={str(p.relative_to(B)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(B.rglob('*')) if p.is_file() and p.name!='BUNDLE_MANIFEST.json'}
 (B/'BUNDLE_MANIFEST.json').write_text(json.dumps({'host':HOST,'remote_root':str(R),'files':files},indent=2))
 target=R/'remote_evidence_bundle.tar.gz'
 with tarfile.open(target,'w:gz',compresslevel=4) as out:out.add(B,arcname=B.name)
 print(target,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
else:print('STAGED',B)
