"""Trace-only source restriction. No production library changes."""
from pathlib import Path
import argparse,shutil,re,json
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();src=Path(a.source);out=Path(a.out);assert not out.exists();shutil.copytree(src,out)
f=out/'cpp/CMakeLists.txt';s=f.read_text();blocks=re.findall(r'  generate_jit_lto_kernels\(\n.*?\n  \)',s,re.S);kept=removed=0
for b in blocks:
 if '/cagra/' in b or '/common/filter' in b or 'common_fragments.hpp' in b and '/filter_matrix.json' in b:kept+=1
 else:s=s.replace(b,'  # HBF trace-only: unrelated JIT family intentionally omitted.');removed+=1
start=s.index('  add_library(\n    cuvs_objs OBJECT');end=s.index('\n  )',start)+len('\n  )')
s=s[:start]+'''  add_library(cuvs_objs OBJECT
    src/core/omp_wrapper.cpp
    src/neighbors/detail/cagra/topk_for_cagra/topk.cu
    ${cuvs_cagra_search_cuda_inst_files}
    src/core/bloom_filter.cu
    src/core/roaring_allowlist.cu
    src/neighbors/roaring_bitmap_filter.cu
    ${CMAKE_CURRENT_BINARY_DIR}/src/selection/select_k_inst_data_f_index_u32.cu
    ${jit_lto_files}
  )'''+s[end:];f.write_text(s)
def prune(x):
 if isinstance(x,dict):
  for k,v in list(x.items()):
   if isinstance(v,list) and v and all(isinstance(y,dict) for y in v):
    if any('data_type' in y for y in v):v=[y for y in v if y.get('data_type','float')=='float']
    if any('smem_dtype' in y for y in v):v=[y for y in v if 'E5M2' not in y.get('smem_dtype','')]
    x[k]=v
   prune(x[k])
 elif isinstance(x,list):
  if x and all(isinstance(y,dict) for y in x):
   if any('data_type' in y for y in x):x[:]=[y for y in x if y.get('data_type','float')=='float']
   if any('smem_dtype' in y for y in x):x[:]=[y for y in x if 'E5M2' not in y.get('smem_dtype','')]
  for y in x:prune(y)
paths=list((out/'cpp/src/neighbors/detail/cagra').rglob('*matrix.json'))+[out/'cpp/src/neighbors/cagra_search_matrix.json']
for path in paths:
 obj=json.loads(path.read_text());prune(obj);path.write_text(json.dumps(obj,indent=2)+'\n')
planner=out/'cpp/src/neighbors/detail/cagra/jit_lto_kernels/cagra_planner_base.hpp'
txt=planner.read_text();txt=txt.replace('std::forward<Lambda>(l).template operator()<tag_smem_e5m2>();','RAFT_FAIL("Trace-only build supports F16 smem only");');planner.write_text(txt)
(out/'TRACE_BUILD_SCOPE.json').write_text(json.dumps(dict(kept_jit_generators=kept,removed_jit_generators=removed,query_dtype='float32',vpq_codebook='half',smem_dtype='F16',search_runtime_gate='MULTI_CTA only, D512 PQ64/PQ128',scope='trace-only search library; no build/IVF/system baseline replacement',compiled=False),indent=2))
