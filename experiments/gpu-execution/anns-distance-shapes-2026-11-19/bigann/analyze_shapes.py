"""CPU-only candidate-ID/page reuse and hypothetical GEMM geometry, real trace."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import pathlib,json,hashlib,shutil,socket
import numpy as np
assert socket.gethostname()=='kexin-server'
P=pathlib.Path('/home/kexin/anns-distance-shapes-20261119/bigann-fixed-r20000')
T=pathlib.Path('/home/kexin/native-anns-io-diagnosis-20261118/demand_diagnostic_v1_quality')
assert json.loads((P/'manifest.json').read_text())['complete']
ids=np.load(P/'ids.npy',mmap_mode='r');N,R=ids.shape
pages=[]
for rid in range(N):
 with np.load(T/f'request_{rid}_demands.npz') as z:pages.append(z['page_keys'])
def summary(v):
 a=np.asarray(v);return dict(mean=float(a.mean()),p50=float(np.median(a)),p99=float(np.quantile(a,.99)),min=float(a.min()),max=float(a.max()))
def reuse(arrays):
 flat=np.concatenate(arrays);unique,counts=np.unique(flat,return_counts=True)
 return dict(occurrences=int(len(flat)),union=int(len(unique)),duplicate_occurrences=int(len(flat)-len(unique)),duplicated_unique=int(np.sum(counts>1)),all_queries_intersection=int(np.sum(counts==len(arrays))),pairwise_intersection_sum=int(np.sum(counts*(counts-1)//2)),max_query_multiplicity=int(counts.max()))
result=dict(complete=True,scope='Fixed contiguous batches of the 1024 actually executed query traces, in rid order. Global IDs decoded from raw records, namespace-preserving pages from trace. Geometry is arithmetic counts, not measured GPU throughput or actual in-flight reuse.',batches={})
allrows=[]
for B in [1,8,32,128]:
 rows=[]
 for lo in range(0,N,B):
  hi=lo+B;ir=reuse([ids[i] for i in range(lo,hi)]);pr=reuse(pages[lo:hi])
  useful=B*R;dense=B*ir['union'];tile=[]
  for tm in [16,32,64]:
   for tn in [16,32,64,128]:
    union_alloc=((B+tm-1)//tm)*tm*((ir['union']+tn-1)//tn)*tn
    grouped_alloc=B*tm*((R+tn-1)//tn)*tn
    tile.append(dict(tile_m=tm,tile_n=tn,tile_k=32,union_gemm_allocated_pairs=int(union_alloc),union_gemm_padding_efficiency=dense/union_alloc,union_gemm_useful_pair_efficiency=useful/union_alloc,per_query_gemm_allocated_pairs=int(grouped_alloc),per_query_gemm_useful_pair_efficiency=useful/grouped_alloc))
  row=dict(batch=B,row_begin=lo,row_end=hi,ids=ir,pages=pr,useful_query_candidate_pairs=useful,union_dense_query_candidate_pairs=dense,union_dense_extra_pairs=dense-useful,union_dense_useful_fraction=useful/dense,union_dense_work_multiplier=dense/useful,id_occurrence_reuse_fraction=ir['duplicate_occurrences']/ir['occurrences'],page_occurrence_reuse_fraction=pr['duplicate_occurrences']/pr['occurrences'],geometry=tile)
  rows.append(row)
 result['batches'][str(B)]=dict(groups=len(rows),fields={key:summary([r[key] for r in rows]) for key in ['union_dense_work_multiplier','union_dense_useful_fraction','id_occurrence_reuse_fraction','page_occurrence_reuse_fraction']},ids={key:summary([r['ids'][key] for r in rows]) for key in rows[0]['ids']},pages={key:summary([r['pages'][key] for r in rows]) for key in rows[0]['pages']},geometry=[dict(tile_m=g['tile_m'],tile_n=g['tile_n'],union_gemm_useful_pair_efficiency=summary([r['geometry'][j]['union_gemm_useful_pair_efficiency'] for r in rows]),union_gemm_padding_efficiency=summary([r['geometry'][j]['union_gemm_padding_efficiency'] for r in rows]),per_query_gemm_useful_pair_efficiency=g['per_query_gemm_useful_pair_efficiency']) for j,g in enumerate(rows[0]['geometry'])])
 allrows.extend(rows)
(P/'shape_statistics.json').write_text(json.dumps(result,indent=2));(P/'shape_batches.json').write_text(json.dumps(allrows,indent=2));shutil.copy2(__file__,P/'analyze_shapes.py')
lines=['# Real BIGANN fixed-R distance shapes','', 'All 1024 real candidate sets have R=20000, D=128. IDs are decoded original uint32 IDs; trace positions are not IDs. Batches are consecutive rid groups, not an assertion that these queries were simultaneously live in the original service.','', '|B|Groups|Mean candidate union|ID occurrence reuse|Page occurrence reuse|Dense-union extra-work multiplier|Useful fraction of dense pairs|','|---:|---:|---:|---:|---:|---:|---:|']
for B,x in result['batches'].items():
 f=x['fields'];lines.append(f"|{B}|{x['groups']}|{x['ids']['union']['mean']:.1f}|{100*f['id_occurrence_reuse_fraction']['mean']:.4f}%|{100*f['page_occurrence_reuse_fraction']['mean']:.4f}%|{f['union_dense_work_multiplier']['mean']:.4f}x|{100*f['union_dense_useful_fraction']['mean']:.4f}%|")
lines+=['','Reuse counts are defined separately: duplicate occurrences = sum of per-query set sizes minus union size; pairwise intersection sums count a vector/page shared by k queries k(k−1)/2 times. All-query intersection and multiplicity are retained per batch. A shared page does not imply a shared candidate ID.','', 'Dense union means computing every query against every unique candidate in its batch, followed by a membership mask preserving each query\'s original 20000 candidates. Required pairs=B×20000; dense pairs=B×union IDs. Extra pairs are not valid extra ANN candidates and cannot be included in top10. Query-to-ID membership must be retained or reconstructed.','', 'Tile geometries enumerate M=16/32/64, N=16/32/64/128, K=32 (D=128 requires no K padding). Dense-union useful efficiency includes both membership sparsity and edge padding. Per-query GEMM geometry assumes one [1,128]×[128,20000] problem per query and pads M to the indicated tile; actual grouped kernels may use a different mapping. These arithmetic fractions are not roofline predictions, measured tensor-core utilization, or proof that GEMM loses. Dedicated kernels may avoid these padded computations.','', 'Split for GPU-kernel experiments: rows[0:128] tuning; rows[128:256] initial confirmation; rows[256:1024] additional confirmation. These separate kernel tuning and confirmation, but all underlying ANN quality queries were already exposed in prior experiments.','', 'Files: vectors.npy uint8[1024,20000,128], ids.npy uint32[1024,20000], queries.npy uint8[1024,128], qids.npy int64[1024]. Candidate order is original trace order. Full CPU integer distance/top10 parity and 16 original-record spot checks per query were required before manifest complete=true.']
(P/'SHAPE_STATISTICS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:10]),flush=True)
