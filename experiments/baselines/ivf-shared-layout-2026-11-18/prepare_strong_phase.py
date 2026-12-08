"""Remote metadata-only freeze creation; execution is a separate root action."""
import argparse,hashlib,json,socket
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def load(p):return json.loads(Path(p).read_text())
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['extract','audit','serve'],required=True);ap.add_argument('--phase',choices=['development','test'],required=True);ap.add_argument('--policy');a=ap.parse_args()
 membership=O/'adaptive_policy_membership_v1/manifest.json';m=load(membership);routes=O/'adaptive_policy_routes_v1/routes.npz'
 assert sha(membership)=='eed39e9412a3d883017d6f8da817aaac338afb5a3e5cceae5b5e6f83868f952b'
 assert sha(routes)=='b265eb2c306d1695fe5282b4c896f1a9fd8ed0bfe44b309305b536c46eaa02da'
 qids=m['train_ids']+m['calibration_ids'] if a.phase=='development' else m['test_ids']
 stem=f'strong_policy_{a.phase}_{a.kind}_v1';D=O/stem;W=O/(stem+'_watchdog');dest=O/(stem+'_root_freeze.json')
 assert not D.exists() and not W.exists() and not dest.exists()
 entry={'extract':'extract_strong_policy_candidates.py','audit':'audit_strong_policy_candidates.py','serve':'serve_strong_policy.py'}[a.kind]
 F=dict(authorized=True,entrypoint=entry,phase=a.phase,query_ids=qids,r_values=[20000,50000,100000],output=str(D),watchdog_dir=str(W),watchdog_sha256=sha(R/'run_strong_phase.py'),limits=dict(wall_seconds=1800,memory_bytes=12*1024**3,output_bytes=2*1024**3,raw_page_bytes=160*1024**3))
 inputs=[membership,routes,B/'query.bin',B/'imi-layout.npz',B/'imi-centers.npz',O/'full6_complete_audit.json']
 stats=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
 if a.phase=='test':
  assert a.policy,'Test requires already frozen policies';policy=Path(a.policy);p=load(policy)
  assert p['complete'] and p['test_used_for_selection'] is False;inputs.append(policy)
  for name,h in p['model_sha256'].items():assert sha(policy.parent/name)==h
  inputs.extend(policy.parent/name for name in p['model_sha256'])
 if a.kind in ('extract','serve'):
  sources=['run_strong_phase.py',entry,'strong_selector.py','strong_selector_candidates_v2.py','selector_standard_primitives.py','selector_air_bridge_v2.so','selector_air_bridge.cpp','strong_policy_features.py','partial_adc_fixed6.py','adaptive_native_producer.py','bounded_select.py','radix_select.py','tiled_select.py']
  inputs.extend([O/'pq8x6_centroids_canonical.npy',O/'native_training1917_v1/parity.json',O/'validation2000_routes.npz',O/'strong_selector_policy_v1.json'])
  # Transitive installed library bindings from the selector qualification freeze.
  sf=O/'selector_dev_root_freeze_v2.json'
  assert sf.exists();inputs.append(sf)
  for path,h in load(sf)['library_sha256'].items():assert sha(path)==h;inputs.append(Path(path))
  F.update(membership_path=str(membership),routes_path=str(routes),passes=3,parity_query_ids=load(O/'partial_adc64_root_freeze_v1.json')['cpu_reference_query_ids'])
  if a.kind=='serve':
   assert a.phase=='test';sources+=['policy_runtime.py','adaptive_r_policy.py','strong_policy_routed_features.py']
   routing_aux=O/'adaptive_policy_routing_aux_v1/routing_aux.npz';aux_complete=O/'adaptive_policy_routing_aux_v1/complete.json'
   assert load(aux_complete)['complete'] and sha(routing_aux)==load(aux_complete)['artifact_sha256']
   inputs.extend([routing_aux,aux_complete]);F['routing_aux_path']=str(routing_aux)
   ref=O/'strong_policy_test_extract_v1/complete.json';assert load(ref)['complete'];inputs.append(ref)
   names=[n for n in ('fixed','n_only','laet_transfer','confidence') if p['policies'][n]['qualified']]
   F.update(policy_bundle_path=str(policy),reference_complete=str(ref),policy_names=names,feature_kinds={n:'none' if n=='fixed' else 'n' if n=='n_only' else 'confidence' for n in names})
  F['source_sha256']={name:sha(R/name) for name in sources}
 else:
  gpu=O/f'strong_policy_{a.phase}_extract_v1/complete.json';terminal=O/f'strong_policy_{a.phase}_extract_v1_watchdog/terminal.json'
  assert load(gpu)['complete'] and load(terminal)['complete'] and load(terminal)['complete_sha256']==sha(gpu)
  inputs += [gpu,terminal,R/'legacy_simulate.py',B/'gt.bin']
  prior_audit_freeze=O/'partial_adc64_cpu_root_freeze_v1.json';old=load(prior_audit_freeze);inputs.append(prior_audit_freeze)
  raw=[Path(x) for x in old['raw_paths']]
  assert len(raw)==2 and all(x.exists() for x in raw)
  for path in raw:assert stat(path)==old['input_stats'][str(path)]
  stats+=raw
  F.update(membership=str(membership),routes_path=str(routes),gpu_complete=str(gpu),gpu_terminal=str(terminal),candidate_dir=str(gpu.parent),raw_paths=list(map(str,raw)),source_sha256=sha(R/entry))
 F['input_sha256']={str(p):sha(p) for p in inputs};F['input_stats']={str(p):stat(p) for p in stats}
 with dest.open('x') as f:json.dump(F,f,indent=2)
 print(json.dumps(dict(path=str(dest),sha256=sha(dest),phase=a.phase,kind=a.kind,queries=len(qids))))
if __name__=='__main__':main()
