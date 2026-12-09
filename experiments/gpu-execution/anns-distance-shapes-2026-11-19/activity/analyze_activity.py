"""Remote CPU analysis of real activity output; fails on incomplete capture."""
import json,argparse
from pathlib import Path
from collections import defaultdict
ap=argparse.ArgumentParser();ap.add_argument('path',type=Path);args=ap.parse_args()
records=[json.loads(x) for x in args.path.read_text().splitlines()];end=[r for r in records if r['type']=='summary'];assert len(end)==1 and end[0]['complete'] and end[0]['kernel_records']>0,end
kernels=[r for r in records if r['type']=='kernel'];assert len(kernels)==end[0]['kernel_records']
def union_ns(intervals):
 total=0;lo=hi=None
 for a,b in sorted(intervals):
  assert a>0 and b>=a
  if hi is None:lo,hi=a,b
  elif a>hi:total+=hi-lo;lo,hi=a,b
  else:hi=max(hi,b)
 return total+(hi-lo if hi is not None else 0)
def category(n):
 n=n.lower()
 if 'select_' in n or 'pick' in n:return 'local_selection'
 if n=='merge' or 'merge10' in n:return 'global_merge'
 if n.startswith('fused'):return 'fused_matrix_and_local_selection'
 if 'gemm' in n or 'gemv' in n or 'cutlass' in n:return 'matrix_name_match_including_possible_coarse_route'
 if 'scan128' in n or 'scan_tiles' in n:return 'dedicated_scan_and_local_selection'
 return 'route_group_setup_or_unclassified'
byname=defaultdict(list);bycat=defaultdict(list)
for r in kernels:byname[r['demangled']].append(r);bycat[category(r['name'])].append(r)
def stats(rr):
 return dict(count=len(rr),duration_sum_ns=sum(r['end_ns']-r['start_ns'] for r in rr),active_union_ns=union_ns([(r['start_ns'],r['end_ns']) for r in rr]))
span=max(r['end_ns'] for r in kernels)-min(r['start_ns'] for r in kernels)
out=dict(metadata=[r for r in records if r['type']=='metadata'],summary=end[0],kernels=stats(kernels),first_to_last_kernel_envelope_ns=span,within_envelope_no_kernel_active_ns=span-union_ns([(r['start_ns'],r['end_ns']) for r in kernels]),by_name={k:dict(stats(v),grid_block_register_variants=[list(z) for z in sorted(set((tuple(r['grid']),tuple(r['block']),r['registers_per_thread']) for r in v))]) for k,v in byname.items()},heuristic_categories={k:stats(v) for k,v in bycat.items()},memcpy_records=[r for r in records if r['type']=='memcpy'],host_markers=[r for r in records if r['type']=='host_marker'],scope='Actual CUPTI kernel activities, instrumentation overhead applies. Sums can overlap; union separately reported. Name categories are heuristic, not Tensor Core/FMA instruction counters. No DRAM/SM utilization counters and no CPU API trace.')
args.path.with_suffix('.summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
