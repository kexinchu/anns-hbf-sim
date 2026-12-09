from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-causal-20261119');f=p/'main.cpp';s=f.read_text();s='''#include <rmm/mr/device/pool_memory_resource.hpp>
#include <rmm/mr/device/cuda_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>
struct PoolGuard {
 rmm::mr::cuda_memory_resource upstream;
 rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource> pool;
 rmm::mr::device_memory_resource* old;
 PoolGuard():pool(&upstream,512ull<<20,2ull<<30),old(rmm::mr::get_current_device_resource()) {if(std::getenv("POOL"))rmm::mr::set_current_device_resource(&pool);}
 ~PoolGuard(){rmm::mr::set_current_device_resource(old);}
};
'''+s
s=s.replace(' const int n=1000000,d=128,nq=512,k=10; raft::resources h;',' const int n=1000000,d=128,nq=512,k=10; PoolGuard pool_guard; raft::resources h;')
f.write_text(s)
f=p/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu';s=f.read_text();start=s.index('void SearcherGPU::SearchClusterQueryPairsQuantizeQuery');a=s[start:]
a=a.replace('        // 1. Fused: build','        stageaudit::mark("reorder_allocations",stream_);\n        // 1. Fused: build',1)
a=a.replace('        // 2. Mark non-warmup','        stageaudit::mark("seed_kernels",stream_);\n        // 2. Mark non-warmup',1)
a=a.replace('        // 3. Compact rest pairs','        stageaudit::mark("mark_tasks",stream_);\n        // 3. Compact rest pairs',1)
a=a.replace('        d_cub_temp.resize(cub_temp_bytes, stream_);','        d_cub_temp.resize(cub_temp_bytes, stream_);\n        stageaudit::mark("compact_workspace",stream_);',1)
a=a.replace('        // 4. Concatenate','        stageaudit::mark("compact_kernel",stream_);\n        // 4. Concatenate',1)
s=s[:start]+a;f.write_text(s);print('PATCHED_POOL_STAGES')
