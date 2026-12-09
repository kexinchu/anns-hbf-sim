"""Create isolated26.10 trace-only source fork; no build or GPU launch."""
import argparse,shutil,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
src=Path(a.source);out=Path(a.out);assert not out.exists();shutil.copytree(src,out)
records=[]
def edit(relative,before,after,count=1):
 path=out/relative;s=path.read_text();assert s.count(before)==count,(relative,s.count(before),before)
 original=hashlib.sha256(s.encode()).hexdigest();s=s.replace(before,after);path.write_text(s);records.append(dict(file=relative,before=original,after=hashlib.sha256(s.encode()).hexdigest()))
base='cpp/src/neighbors/detail/cagra/'
# Explicit C++ trace-only parameters; caller must use matching fork headers and library.
param='cpp/include/cuvs/neighbors/cagra.hpp'
edit(param,'struct search_params : cuvs::neighbors::search_params {','struct search_params : cuvs::neighbors::search_params {\n  void* hbf_trace_state = nullptr;\n  uint32_t hbf_trace_query_base = 0;')
edit(base+'compute_distance.hpp','    uint32_t extra_word2;','    uint32_t extra_word2;\n    void* hbf_trace_state = nullptr;\n    uint32_t hbf_trace_query_base = 0;\n    uint32_t hbf_trace_round = 0;')
# Header provides atomic append helper; trace ABI expanded consistently across source build.
pth=out/(base+'trace_capture.cuh');shutil.copyfile(Path(__file__).with_name('trace_capture.cuh'),pth)
for relative in ['jit_lto_kernels/search_multi_cta_jit.cuh','jit_lto_kernels/compute_distance_impl.cuh']:
 path=out/(base+relative);s=path.read_text();s='#include "../trace_capture.cuh"\n'+s;path.write_text(s)
# Inject context into actual GPU descriptor after official placement construction.
f=base+'compute_distance_vpq-impl.cuh'
path=out/f;s=path.read_text();start=s.index('  vpq_dataset_descriptor_init_kernel(');end=s.index('\n{',start)
needle=s[start:end];edit(f,needle,needle.replace('uint32_t dim)','uint32_t dim, void* hbf_trace_state, uint32_t hbf_trace_query_base)'))
edit(f,'    encoded_dataset_ptr, encoded_dataset_dim, vq_code_book_ptr, pq_code_book_ptr, size, dim);\n}', '    encoded_dataset_ptr, encoded_dataset_dim, vq_code_book_ptr, pq_code_book_ptr, size, dim);\n  out->args.hbf_trace_state = hbf_trace_state;\n  out->args.hbf_trace_query_base = hbf_trace_query_base;\n  out->args.hbf_trace_round = 0;\n}')
edit(f,'                                                                               dim);','                                                                               dim, params.hbf_trace_state, params.hbf_trace_query_base);')
# Score events include initial/random nodes and post-filter actual computed candidate nodes.
f=base+'jit_lto_kernels/compute_distance_impl.cuh'
needle='  const auto* dataset_ptr =\n    DescriptorT::encoded_dataset_ptr(args) +'
edit(f,needle,'  if ((threadIdx.x & (DescriptorT::kTeamSize - 1)) == 0)\n    hbf_trace_record(args.hbf_trace_state, args.hbf_trace_query_base + blockIdx.y, blockIdx.x, args.hbf_trace_round, 2, uint32_t(dataset_index));\n'+needle)
# One graph expansion per selected parent, at the real multi-CTA traversal point.
f=base+'jit_lto_kernels/search_multi_cta_jit.cuh'
needle='    // Compute the norms between child nodes and query node using JIT version'
edit(f,needle,'''    if (threadIdx.x == 0) {
      const_cast<dataset_descriptor_base_t<DataT, IndexT, DistanceT>*>(smem_desc)->args.hbf_trace_round = iter + 1;
      const auto parent_slot = parent_indices_buffer[0];
      if (parent_slot != invalid_index) {
        const auto parent_node = result_indices_buffer[parent_slot] & ~index_msb_1_mask;
        hbf_trace_record(smem_desc->args.hbf_trace_state,
          smem_desc->args.hbf_trace_query_base + query_id, cta_id, iter + 1, 1, uint32_t(parent_node));
      }
    }
    __syncthreads();
'''+needle)
(out/'HBF_TRACE_FORK.json').write_text(json.dumps(dict(prepared=True,compiled=False,runtime_validated=False,production_timing_eligible=False,source=str(src),changes=records,event_types={'1':'graph_parent_expanded','2':'code_scored'},limitations=['multi_cta VPQ only','reject overflow','source query offset set by caller','no physical-ready timestamp','no source-indices remapping support','unmodified official library remains timing baseline']),indent=2))
