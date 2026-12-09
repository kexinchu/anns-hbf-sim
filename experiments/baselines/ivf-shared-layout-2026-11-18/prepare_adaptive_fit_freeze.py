"""Remote metadata-only model-fit freeze; never reads test quality."""
import json,hashlib,socket
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
 assert socket.gethostname()=='kexin-server'
 membership=O/'adaptive_policy_membership_v1/manifest.json'
 assert sha(membership)=='eed39e9412a3d883017d6f8da817aaac338afb5a3e5cceae5b5e6f83868f952b'
 m=load(membership);ids=m['train_ids']+m['calibration_ids']
 gpu=O/'strong_policy_development_extract_v1/complete.json';quality=O/'strong_policy_development_audit_v1/complete.json'
 feature_complete=O/'adaptive_policy_routed_development_features_v1/complete.json';fc=load(feature_complete);assert fc['complete'] and fc['query_ids']==ids and fc['unchanged_columns_exact']
 feature_path=Path(fc['features_path']);assert sha(feature_path)==fc['features_sha256']
 inputs=[membership,gpu,quality,gpu.parent/'features.npz',gpu.parent/'rows.jsonl',feature_complete,feature_path]
 for p,h in fc['input_sha256'].items():assert sha(p)==h;inputs.append(Path(p))
 for c in (gpu,quality):
  z=load(c);assert z['complete'] and z['query_ids']==ids
  terminal=c.parent.with_name(c.parent.name+'_watchdog')/'terminal.json';t=load(terminal)
  assert t['complete'] and t['returncode']==0 and t['complete_sha256']==sha(c) and t['freeze_sha256']==z['freeze_sha256'];inputs.append(terminal)
 assert sha(gpu.parent/'features.npz')==load(gpu)['features_sha256'] and sha(gpu.parent/'rows.jsonl')==load(gpu)['rows_sha256']
 import lightgbm.basic as lb,lightgbm,numpy,scipy
 assert lightgbm.__version__=='4.6.0';inputs.append(Path(lb._LIB._name))
 sources=['fit_adaptive_r_policy.py','adaptive_r_policy.py','policy_runtime.py','prepare_adaptive_fit_freeze.py','strong_policy_routed_features.py','strong_policy_features.py','prepare_development_routed_features.py']
 output=O/'adaptive_policy_fit_v1';dest=O/'adaptive_policy_fit_draft_freeze_v1.json';assert not output.exists() and not dest.exists()
 F=dict(authorized_fit=False,phase='development',wall_seconds=120,membership=str(membership),quality_complete=str(quality),gpu_complete=str(gpu),output=str(output),
  feature_complete=str(feature_complete),feature_path=str(feature_path),inputs={str(p):sha(p) for p in inputs},sources={p:sha(R/p) for p in sources},environment=dict(lightgbm=lightgbm.__version__,numpy=numpy.__version__,scipy=scipy.__version__),test_quality_access=False)
 with dest.open('x') as f:json.dump(F,f,indent=2)
 print(json.dumps(dict(path=str(dest),sha256=sha(dest),authorized_fit=False)))
if __name__=='__main__':main()
