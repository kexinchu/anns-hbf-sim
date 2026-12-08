"""Compare cached grouped implementation with uncached per-list reference, same policy."""
import argparse,json
from pathlib import Path
import numpy as np,cupy as cp
from engine import Search as Reference,fbin
from engine_cached import Search
p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);cp.get_default_memory_pool().set_limit(size=8*1024**3-128*1024**2);q=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');rows=[]
for kind in ('A','B','C'):
 ref=Reference(a.export,'/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin','FUNCTIONAL');ref.begin_rep();got=Search(a.export,'/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin','FUNCTIONAL');got.begin_rep()
 for lo in (0,32):
  aa,ad,ac,ar=ref.search(np.ascontiguousarray(q[lo:lo+32]),kind);bb,bd,bc,br=got.search(np.ascontiguousarray(q[lo:lo+32]),kind);assert np.array_equal(aa,bb);assert np.array_equal(ac,bc);assert np.array_equal(ad,bd);assert ar['waves']==br['waves'] or [w.get('per_query_probes') for w in ar['waves']]==[w.get('per_query_probes') for w in br['waves']]
  np.savez(a.out/f'{kind}_{lo}.npz',reference_ids=aa,cached_ids=bb,reference_candidates=ac,cached_candidates=bc,distances=bd);row=dict(kind=kind,lo=lo,all_ids_candidates_distances_bitwise_equal=True,reference_gpu_ms=ar['gpu_event_envelopes_ms'],cached_grouped_gpu_ms=br['gpu_event_envelopes_ms'],cache=br['payload_cache'],memory=br['memory']);rows.append(row);print(json.dumps(row),flush=True);(a.out/'rows.json').write_text(json.dumps(rows,indent=2))
 del ref,got;cp.get_default_memory_pool().free_all_blocks()
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,scope='Real q0:64 per family, same candidate policy, cached grouped vs uncached per-list reference. Not full evaluation quality.'),indent=2))
