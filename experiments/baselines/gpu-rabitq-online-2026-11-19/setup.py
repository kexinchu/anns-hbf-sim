from pathlib import Path
import shutil
r=Path('/home/kexin/gpu-rabitq-online-20261119'); b=Path('/home/kexin/gpu-rabitq-causal-20261119'); a=Path('/home/kexin/gpu-rabitq-feedback-20261119')
r.mkdir(exist_ok=True)
for d in ['upstream','obj']:shutil.copytree(b/d,r/d,dirs_exist_ok=True)
for f in ['build.py','link.py','run.sh','audit.hpp']:(r/f).write_text((b/f).read_text().replace(str(b),str(r)))
p=r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu'
s=(a/'query_original.cu').read_text().replace('#include <cstdint>','#include <cstdint>\n#include <cstdlib>')
s=s.replace('  RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props, dev_id));','''  static thread_local int cached_id=-1;
  static thread_local cudaDeviceProp cached_props{};
  if(cached_id==dev_id){dev_props=cached_props;}
  else{RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props,dev_id));cached_id=dev_id;cached_props=dev_props;}''',1)
marker='  const size_t output_slots_per_query ='
addition='''  if (const char* tile_env = std::getenv("FEEDBACK_TILE")) {
    uint32_t tile = static_cast<uint32_t>(std::atoi(tile_env));
    RAFT_EXPECTS(tile >= topk, "feedback tile must contain at least k vectors");
    if (use_block_sort && tile < max_candidates_per_pair) {
      split_range_size = tile;
      split_max_blocks_per_pair = (max_cluster_size + tile - 1) / tile;
      max_candidates_per_pair = tile;
      size_t split_grid_dim = num_pairs * split_max_blocks_per_pair;
      RAFT_EXPECTS(split_grid_dim <= std::numeric_limits<uint32_t>::max(), "feedback grid overflow");
      gridDim = static_cast<uint32_t>(split_grid_dim);
    }
  }

'''
assert marker in s;s=s.replace(marker,addition+marker,1);p.write_text(s);(r/'query_tile.cu').write_text(s)
s=(b/'main.cpp').read_text()
s=s.replace('const int n=1000000,d=128,nq=512,k=10;', 'const int n=1000000,raw_d=getenv("HIGH_DIM")?960:96,d=getenv("HIGH_DIM")?1024:128,nq=512,k=10;')
s=s.replace('nq*96','nq*raw_d').replace('i*96,96','i*raw_d,raw_d')
s=s.replace('auto raw=read<float>("/home/kexin/GPU-CPU-ANNS/data/deep10m.fbin",n*96,8);','auto raw=read<float>(getenv("HIGH_DIM")?"base.f32":"/home/kexin/GPU-CPU-ANNS/data/deep10m.fbin",n*raw_d,getenv("HIGH_DIM")?0:8);')
s=s.replace('float* dx;ck(cudaMalloc(&dx,x.size()*4));ck(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));','raw.clear();raw.shrink_to_fit();')
s=s.replace('p.kmeans_n_iters=20;','p.kmeans_n_iters=20;p.force_streaming=true;p.streaming_batch_size=25000;')
s=s.replace('raft::make_device_matrix_view<const float,int64_t,raft::row_major>(dx,n,d)','raft::make_host_matrix_view<const float,int64_t,raft::row_major>(x.data(),n,d)')
s=s.replace('ck(cudaFree(dx));','')
s=s.replace('std::cerr<<"BUILD_DONE\\n";','std::cerr<<"BUILD_DONE_RELOAD_REQUIRED\\n";return 0;')
(r/'main.cpp').write_text(s)
for f in ['index.bin','queries.f32','truth.u32']:
 p=r/f
 if not p.exists():p.symlink_to(a/f)
print(r)
