from pathlib import Path
root=Path('/home/kexin/gpu-rabitq-feedback-20261119'); base=root/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index'
p=base/'searcher_gpu_common.cuh'; s=p.read_text();s=s.replace('struct ComputeInnerProductsKernelParams {','struct ComputeInnerProductsKernelParams {\n  unsigned long long* fb_records = nullptr;\n  float* fb_lbs = nullptr;\n  int fb_mode = 0;');p.write_text(s)
p=base/'searcher_gpu_quantize_query.cu';s=p.read_text();(root/'query_original.cu').write_text(s)
s=s.replace('#include <cstdint>','#include <cstdint>\n#include <fstream>\n#include <cstdlib>\n#include <vector>')
s=s.replace('static constexpr bool kEnableSmallBatchQueryByteLut', '__device__ __forceinline__ unsigned long long fb_time(){unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;}\n\nstatic constexpr bool kEnableSmallBatchQueryByteLut')
start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut')
end=s.index('__inline__ __device__ float warpReduceSum',start)
a=s[start:end]
a=a.replace('  float threshold = params.d_threshold[query_idx];','''  float threshold = params.d_threshold[query_idx];
  auto* fb = params.fb_records ? params.fb_records + size_t(block_id)*24 : nullptr;
  if(fb && tid==0){fb[0]=fb_time();fb[9]=query_idx;fb[10]=cluster_idx;fb[13]=__float_as_uint(threshold);fb[17]=range_len;fb[18]=num_threads;}
''')
a=a.replace('  const int candidate_count =','  int candidate_count =',1)
marker='  if (candidate_count == 0 && params.pairs_query_major) {'
insert='''  __shared__ float fb_fresh;
  __shared__ int fb_kept, fb_prefix[32];
  if (params.fb_mode || fb) {
    if(tid==0){
      if(fb){fb[1]=fb_time();fb[11]=candidate_count;}
      fb_fresh=__int_as_float(atomicAdd((int*)(params.d_threshold+query_idx),0));
      fb_kept=0;
      if(fb){fb[2]=fb_time();fb[14]=__float_as_uint(fb_fresh);}
    }
    __syncthreads();
    for(int tile=0;tile<candidate_count;tile+=num_threads){
      int pos=tile+tid,vi=0;float ip0=0,lb=INFINITY;
      if(pos<candidate_count){
        vi=shared_candidate_indices[pos];ip0=shared_candidate_ips[pos];
        float3 f=reinterpret_cast<const float3*>(params.d_short_factors)[cluster_start_index+vi];
        lb=f.x+q_g_add+f.y*(ip0+q_k1xsumq)-f.z*q_g_error;
        if(fb)params.fb_lbs[size_t(block_id)*params.max_candidates_per_pair+pos]=lb;
      }
      bool keep=pos<candidate_count && lb<fb_fresh;
      unsigned mask=__ballot_sync(0xffffffff,keep);int lane=tid%32,warp=tid/32;
      if(lane==0)fb_prefix[warp]=__popc(mask);
      __syncthreads();
      if(tid==0){int z=fb_kept;for(int w=0;w<num_threads/32;w++){int v=fb_prefix[w];fb_prefix[w]=z;z+=v;}fb_kept=z;}
      __syncthreads();
      if(params.fb_mode && keep){int dst=fb_prefix[warp]+__popc(mask & ((1u<<lane)-1));shared_candidate_indices[dst]=vi;shared_candidate_ips[dst]=ip0;}
      __syncthreads();
    }
    if(fb && tid==0){fb[12]=fb_kept;fb[3]=fb_time();}
    if(params.fb_mode)candidate_count=fb_kept;
  }
'''
assert marker in a;a=a.replace(marker,insert+marker)
# moment all IP2 complete before refined scores and queue.add
mark='        for (int round = 0; round < candidates_per_thread; round++) {'
a=a.replace(mark,'        if(fb && tid==0)fb[4]=fb_time();\n'+mark)
a=a.replace('        queue.done((uint8_t*)shared_mem_raw_2);','        if(fb && tid==0)fb[5]=fb_time();\n        queue.done((uint8_t*)shared_mem_raw_2);')
a=a.replace('      __syncthreads();\n\n      if (tid == 0 && max_topk_dist > 0', '      if(fb && tid==0){fb[6]=fb_time();fb[15]=__float_as_uint(max_topk_dist);}\n      __syncthreads();\n\n      if (tid == 0 && max_topk_dist > 0')
a=a.replace('        atomicMin((int*)(params.d_threshold + query_idx), __float_as_int(max_topk_dist));','''        if(fb)fb[7]=fb_time();
        int prev=atomicMin((int*)(params.d_threshold + query_idx), __float_as_int(max_topk_dist));
        if(fb){fb[8]=fb_time();fb[16]=static_cast<unsigned>(prev);}
''')
s=s[:start]+a+s[end:]
marker='  if (!use_4bit) {\n'
idx=s.index(marker,s.index('  kernelParams.ip_variant'))
host='''  const char* fb_path=std::getenv("FB_TRACE");
  int fb_mode=std::getenv("FB_MODE")?std::atoi(std::getenv("FB_MODE")):0;
  auto fb_rec=raft::make_device_vector<unsigned long long,int64_t>(handle_,fb_path?size_t(gridDim)*24:0);
  auto fb_lbs=raft::make_device_vector<float,int64_t>(handle_,fb_path?size_t(gridDim)*max_candidates_per_pair:0);
  if(fb_path){RAFT_CUDA_TRY(cudaMemsetAsync(fb_rec.data_handle(),0,size_t(gridDim)*24*8,stream_));}
  kernelParams.fb_records=fb_path?fb_rec.data_handle():nullptr;
  kernelParams.fb_lbs=fb_path?fb_lbs.data_handle():nullptr;
  kernelParams.fb_mode=fb_mode;
'''
s=s[:idx]+host+s[idx:]
marker='    /* sorted = */ false);\n'
idx=s.rindex(marker)+len(marker)
dump='''  if(fb_path){
    static unsigned seq=0;std::string stem=std::string(fb_path)+"_"+std::to_string(seq++);
    std::vector<unsigned long long> rec(size_t(gridDim)*24);
    std::vector<float> lbs(size_t(gridDim)*max_candidates_per_pair);
    RAFT_CUDA_TRY(cudaMemcpyAsync(rec.data(),fb_rec.data_handle(),rec.size()*8,cudaMemcpyDeviceToHost,stream_));
    RAFT_CUDA_TRY(cudaMemcpyAsync(lbs.data(),fb_lbs.data_handle(),lbs.size()*4,cudaMemcpyDeviceToHost,stream_));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream_));
    std::ofstream rf(stem+".rec",std::ios::binary);rf.write((char*)rec.data(),rec.size()*8);
    std::ofstream lf(stem+".lbs",std::ios::binary);lf.write((char*)lbs.data(),lbs.size()*4);
    std::ofstream mf(stem+".meta");mf<<gridDim<<" "<<max_candidates_per_pair<<" "<<num_queries<<" "<<nprobe<<" "<<fb_mode<<"\\n";
  }
'''
s=s[:idx]+dump+s[idx:];p.write_text(s)
print('PATCHED')
