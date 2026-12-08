import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119');rows=[]
paths=list((root/'t2i').glob('activity*.jsonl'))+list((root/'bigann-activity').glob('*/*.jsonl'))
for f in sorted(paths):
 rr=[json.loads(x) for x in f.read_text().splitlines()];end=[r for r in rr if r['type']=='summary'];assert len(end)==1 and end[0]['complete'] and end[0]['kernel_records']>0
 kk=[r for r in rr if r['type']=='kernel'];t2i='t2i' in f.parts;group=[r for r in kk if r['name']=='group'];boundary=group[0]['start_ns'] if group else None;cats=defaultdict(int)
 for k in kk:
  n=k['demangled'].lower();short=k['name'];elapsed=k['end_ns']-k['start_ns']
  if short.startswith('fused'):cat='fused_distance_and_local_top10'
  elif 'select_scores' in n or 'select_exact' in n or short=='select256':cat='local_top10'
  elif short in ('merge','merge1024'):cat='global_merge'
  elif short.startswith('convert_'):cat='layout_conversion_and_norms'
  elif short=='make_keys':cat='dot_to_exact_distance_keys'
  elif short in ('warp_u8','warp_dp'):cat='distance'
  elif 'gemm' in n or 'gemv' in n or 'cutlass' in n:cat='coarse_matrix' if boundary is not None and k['start_ns']<boundary else 'candidate_matrix'
  else:cat='other_route_group_setup'
  cats[cat]+=elapsed
 sm=json.loads(f.with_suffix('.summary.json').read_text())
 rows.append(dict(file=str(f.relative_to(root)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),kernel_records=len(kk),kernel_activity_sum_ms=sm['kernels']['duration_sum_ns']/1e6,kernel_active_union_ms=sm['kernels']['active_union_ns']/1e6,categories_kernel_duration_sum_ms={k:v/1e6 for k,v in cats.items()},drops=end[0]['dropped_records'],invalid_timestamps=end[0]['invalid_timestamps'],errors=end[0]['errors'],classification='Known source kernel names; matrix prior to group is T2I coarse matrix. Raw per-name records preserved.'))
stages=[]
for f in (root/'t2i').glob('stages_*.json'):
 d=json.loads(f.read_text())
 for r in d['rows']:stages.append(dict(method=r['method'],batch=r['batch'],stage_means_ms={k:float(np.mean(v['graph_gpu_span_ms'])) for k,v in r['isolated_stage_graphs'].items()},IDs_routes_agree=r['crossmethod_set_agreement']==1.0,scope='Independent stage graphs, cache states differ. Do not add as a causal endpoint decomposition.'))
result=dict(activity_rows=rows,isolated_graph_stage_rows=stages,scope='Actual CUPTI kernel activity durations from single profiled batches, not ordinary benchmark repetitions. Instrumentation overhead applies; overlapping kernel durations sum above union. No DRAM byte or SM/FMA/Tensor utilization counters.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(root/'activity/activity_comparison.json').write_text(json.dumps(result,indent=2))
for r in rows:print(r['file'],r['categories_kernel_duration_sum_ms'])
