"""Existing route/count metadata only. No raw records, query rows or GPU."""
from pathlib import Path
import json,hashlib,numpy as np,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((O/'training1917_membership_v1/manifest.json').read_text());z=np.load(O/'validation2000_routes.npz');counts=np.load(B/'imi-layout.npz')['counts']
assert np.array_equal(z['query_ids'],np.arange(2000));train=m['train_query_ids'];ev=m['uniform64'];allq=train+ev;assert len(allq)==1981 and len(set(allq))==1981
route=z['probes'];cells=set(map(int,route[allq].ravel()));cached=set(map(int,json.loads((O/'geometry_qualified16/cache_manifest.json').read_text())['cells']));missing=cells-cached
sums={q:sum(map(int,counts[route[q]])) for q in allq};maxcell=max(int(counts[c]) for c in cells);maxroute=max(sums.values())
assert maxcell*maxcell*65025<2**63
out=dict(scope='Frozen train1917+uniform64 metadata preflight only; no raw payload or candidate production',train_queries=1917,eval_queries=64,all_queries=1981,cells=len(cells),missing_cells=len(missing),max_cell_vectors=maxcell,max_routed_vectors=maxroute,construction_raw_bytes=sum(int(counts[c])*132 for c in missing),packed_inverse_bytes=sum(int(counts[c])*4 for c in cells),train_code_score_bytes=sum(sums[q]*6 for q in train),eval_code_score_bytes=sum(sums[q]*6 for q in ev),eval_raw_quality_bytes_cap=sum(sums[q]*132 for q in ev),train_raw_quality_bytes=0,construction_memory_bound_bytes=512*maxcell+1024**3,adapter_memory_bound_bytes=96*maxroute+512*maxcell+1536*1024**2,scope_note='Quality cap permits one full routed cell read per eval query; actual adapter reads only cells in selected old/new union. Code bytes count repeated route use acrossqueries. Hash/provenance reads and I/O accounting separate.',input_sha256={str(p):sha(p) for p in [O/'training1917_membership_v1/manifest.json',O/'validation2000_routes.npz',B/'imi-layout.npz',O/'geometry_qualified16/cache_manifest.json']},source_sha256=sha(Path(__file__)))
assert out['construction_memory_bound_bytes']<14*1024**3 and out['adapter_memory_bound_bytes']<14*1024**3
p=O/'geometry_native1917_preflight.json';assert not p.exists();p.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
