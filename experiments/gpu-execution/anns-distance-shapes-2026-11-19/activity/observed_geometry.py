"""CPU-only capacity geometry derived from actual CUPTI-selected CUTLASS names.
Official v3.5.1 generator checked separately; these are geometric capacities,
not measured issued instructions, predicated work or achieved utilization.
"""
import json,re,hashlib
from pathlib import Path
import numpy as np
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119');out=[]
source_urls=['https://github.com/NVIDIA/cutlass/blob/v3.5.1/python/cutlass_library/library.py','https://github.com/NVIDIA/cutlass/blob/v3.5.1/python/cutlass_library/gemm_operation.py']
def records(path):return [json.loads(x) for x in path.read_text().splitlines()]
def extract(k):
 name=k['demangled'];match=re.search(r'_(\d+)x(\d+)_(\d+)x(\d+)(?:_[a-z]+)?_align\d+',name);assert match,name
 return tuple(map(int,match.groups()))
def capacity(M,N,K,tile):
 tm,tn,tk,stages=tile;M=np.asarray(M,np.int64);N=np.asarray(N,np.int64)
 useful=int(np.sum(M*N))*K;cells=int(np.sum(((M+tm-1)//tm)*tm*((N+tn-1)//tn)*tn));extentK=(K+tk-1)//tk*tk
 return dict(problem_count=int(M.size),useful_multiply_slots=useful,logical_mn_tile_count=int(np.sum(((M+tm-1)//tm)*((N+tn-1)//tn))),mn_tile_capacity_pairs=cells,K=K,K_tile_extent=extentK,tile_capacity_multiply_slots=cells*extentK,useful_over_tile_capacity=useful/(cells*extentK),tile_capacity_over_useful=cells*extentK/useful,api_external_padding_pairs=0,threadblock_tile_M=tm,threadblock_tile_N=tn,threadblock_tile_K=tk,pipeline_stages=stages)
f=root/'t2i/activity_grouped_fast_1024_b1024.jsonl';rr=records(f);kk=[r for r in rr if r['type']=='kernel' and 'sgemm_grouped' in r['name']];assert len(kk)==1;k=kk[0];tile=extract(k);assert tile==(128,128,8,4)
d=np.load(root/'t2i/evaluation_inputs.npz');sz=d['sizes']
for route in sorted((root/'t2i').glob('routes_b*.npy')):
 r=np.load(route);c=np.bincount(r.ravel(),minlength=len(sz));active=c>0;is_observed=route.name=='routes_b1024_0.npy'
 out.append(dict(workload='T2I full-list FP32',batch=len(r),route_file=route.name,route_array_sha256=hashlib.sha256(r.tobytes()).hexdigest(),kernel_observed_for_this_batch=is_observed,geometry_status='actual observed kernel name and actual profiled batch' if is_observed else 'conditional application of the B1024 lo0 observed tile; kernel selection not separately profiled for this batch',kernel_record=k if is_observed else None,reference_observed_kernel_name=k['demangled'],geometry=capacity(sz[active],c[active],200,tile)))
for variant in ('batched_f16','grouped_f32'):
 f=root/f'bigann-activity/{variant}/activity_bigann_b128_{variant}.jsonl'
 if not f.exists():continue
 rr=records(f);kk=[r for r in rr if r['type']=='kernel' and 'cutlass::Kernel2<' in r['demangled']];assert len(kk)==1,(variant,kk);k=kk[0];tile=extract(k)
 shapes=np.load(root/'bigann-data/vectors.npy',mmap_mode='r').shape;B=128;R,K=shapes[1:]
 out.append(dict(workload='BIGANN frozen candidates',batch=B,variant=variant,kernel_observed_for_this_batch=True,geometry_status='actual observed kernel name and actual profiled batch',kernel_record=k,geometry=capacity(np.full(B,R),np.ones(B,np.int64),K,tile)))
result=dict(rows=out,official_generator_sources=source_urls,interpretation='M x N _ K x pipeline stages for CUTLASS pre-SM90 TileDescription.procedural_name. Applied to actual cuBLAS-dispatched type names as a naming-convention inference; exact embedded generated source is not available. API external zero padding does not imply full internal tile occupancy. Logical tile count is not launch-grid CTA count, especially for persistent grouped scheduling. No hardware utilization or issued-FMA counters.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(root/'activity/observed_kernel_geometry.json').write_text(json.dumps(result,indent=2))
for r in out:
 if r['kernel_observed_for_this_batch']:print(r['workload'],r.get('variant'),r['batch'],r['geometry'],r['kernel_record']['grid'],r['kernel_record']['block'],r['kernel_record']['registers_per_thread'])
