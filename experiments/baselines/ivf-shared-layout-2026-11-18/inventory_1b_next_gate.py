"""Read existing metadata only; no fitting or GPU imports."""
from pathlib import Path
import json,hashlib,numpy as np,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6'
def load(p):return json.loads(p.read_text())
q64=load(O/'ordinary_serving_sample64_6_custom_v1/results.json')['config']['qids']
q16=[r['qid'] for r in load(O/'gpu_full_resident_qualified16_6b_r50000.json')['rows']]
conf=load(O/'native_confirmation/results.json');qc=conf['config']['query_ids']
qo=[r['qid'] for r in load(O/'confirmation.json')['queries']]
counts=np.load('/data/bigann1b-gate/imi-layout.npz')['counts'];cells=set()
for q in q64:
 with np.load(O/f'ordinary_serving_sample64_6_custom_v1/q{q}_pass0.npz') as z:cells.update(map(int,z['cells']))
cache=load(O/'geometry_qualified16/cache_manifest.json');existing=set(map(int,cache['cells']));missing=cells-existing
out=dict(scope='Read-only source/manifest/route-metadata inventory; no fitting, new query vectors, candidate production or GPU context',ordinary64=q64,qualified16=q16,qualified16_overlap64=sorted(set(q16)&set(q64)),validation_other_available=[111,354])
used=set(range(2000))|set(qc)|set(qo)
out['confirmation']=dict(native_count=len(qc),old_cpu_count=len(qo),overlap=len(set(qc)&set(qo)),known_used_public_union=len(used),remaining_not_certified_unused_count=10000-len(used),scope='Remaining count is NOT certified untouched; excludes only these three recorded cohorts')
out['geometry64']=dict(routed_unique_cells=len(cells),cached_cells=len(cells&existing),missing_cells=len(missing),total_vectors=sum(int(counts[c]) for c in cells),missing_vectors=sum(int(counts[c]) for c in missing),missing_raw_bytes=sum(int(counts[c])*132 for c in missing),permutation_bytes=sum(int(counts[c])*4 for c in cells),existing_cache_bytes=sum(p.stat().st_size for p in (O/'geometry_qualified16/cell_cache').glob('*.npy')))
out['native_confirmation_score_bindings']=dict(complete=conf['complete'],rows6=sum(r['model']=='pq8x6' for r in conf['rows']),all_full_score_hash=all('gpu_scores_sha256' in r for r in conf['rows']))
out['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),R/'geometry_qualified16.py',R/'geometry_1b_q1793.py',R/'native_confirm_full6.py',R/'ordinary_serving.py']}
path=O/'next_gate_readonly_inventory.json';assert not path.exists();path.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
