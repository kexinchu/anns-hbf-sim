"""CPU/source-only draft freeze. Never authorizes or launches GPU work."""
import json,hashlib,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
M=O/'training1917_membership_v1/manifest.json';m=json.loads(M.read_text());ordinary=O/'ordinary_serving_sample64_6_custom_v1/results.json';qualified=O/'gpu_full_resident_qualified16_6b_r50000.json';control=O/'native_confirmation_validation_b5c6f9d83db3/results.json'
sources=['extract_native6_training.py','run_native6_training.py','ordinary_serving.py','adaptive_native_producer.py','bounded_select.py','tiled_select.py','radix_select.py']
inputs=[ordinary,qualified,O/'full_pq8x6_complete.json',O/'full6_complete_audit.json',O/'validation2000_routes.npz',control,O/'pq8x6_centroids_canonical.npy',O/'pq8x6.faiss',B/'imi-layout.npz',B/'imi-centers.npz']
refs=[O/f'ordinary_serving_sample64_6_custom_v1/q{q}_pass{r}.npz' for q in m['uniform64'] for r in range(3)]
refs += [O/f'full_native_qualified16_6b_r50000_q{q}.npz' for q in m['qualified16']]
refs += [control]+[control.parent/'pq8x6'/f'q{q}.npz' for q in [111,354]]
parity=sorted(set(m['uniform64'])|set(m['qualified16'])|{111,354});assert len(parity)==82
F=dict(authorized=False,policy=dict(bits=6,R=50000,method='custom',driver_reserve_bytes=8388608,rmm_limit_bytes=0,full_only=True),source_sha256={n:sha(R/n) for n in sources},membership_sha256=sha(M),input_sha256={str(p):sha(p) for p in inputs},reference_file_sha256={str(p):sha(p) for p in refs},parity_query_ids=parity,parity_count=82,uniform_parity_count=64,environment=json.loads(ordinary.read_text())['config']['environment'],scope='Draft only; root authorization required. Fixed1917training;64+18excluded controls; full-only actual GPU score hashes; no raw rerank, geometry, timing claim or new query set.')
p=O/'native_training1917_draft_freeze.json';assert not p.exists();p.write_text(json.dumps(F,indent=2));print(json.dumps(dict(path=str(p),sha256=sha(p),authorized=False,sources=F['source_sha256'],reference_files=len(refs)),indent=2))
