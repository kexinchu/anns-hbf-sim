from pathlib import Path
import sys
r=Path('/home/kexin/gpu-rabitq-online-20261119');v=sys.argv[1]
s=(r/f'query_{v}.cu').read_text().replace('#include <cstdint>','#include <cstdint>\n#include <fstream>\n#include <vector>\n#include "'+str(r/'audit.hpp')+'"')
start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start)
a=s[start:end]
a=a.replace('  float threshold = params.d_threshold[query_idx];','''  float threshold = params.d_threshold[query_idx];
  auto* trace = params.a_rec ? params.a_rec + size_t(block_id)*16 : nullptr;
  if(trace && tid==0){trace[0]=trace_time();trace[3]=query_idx;trace[4]=range_len;trace[7]=__float_as_uint(threshold);trace[14]=cluster_idx;}
''',1)
marker='    min(num_candidates, static_cast<int>(params.max_candidates_per_pair));'
a=a.replace(marker,marker+'\n  if(trace && tid==0){trace[1]=trace_time();trace[5]=candidate_count;}\n',1)
marker='  if (candidate_count == 0 && params.pairs_query_major) {'
thr='fresh_threshold' if v=='recheck' else 'threshold'
a=a.replace(marker,'  if(trace && tid==0){trace[6]=candidate_count;trace[2]=trace_time();trace[12]=__float_as_uint('+thr+');}\n'+marker,1)
a=a.replace('        atomicMin((int*)(params.d_threshold + query_idx), __float_as_int(max_topk_dist));','''        int prev = atomicMin((int*)(params.d_threshold + query_idx), __float_as_int(max_topk_dist));
        if(trace){trace[8]=trace_time();trace[9]=__float_as_uint(max_topk_dist);trace[10]=static_cast<unsigned>(prev);}
''',1)
idx=a.rfind('\n}')
a=a[:idx]+'\n  if(trace && tid==0)trace[2]=trace_time();'+a[idx:]
s=s[:start]+'__device__ __forceinline__ unsigned long long trace_time(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}\n'+a+s[end:]
marker='  if (!use_4bit) {\n';idx=s.index(marker,s.index('  kernelParams.ip_variant'))
host='''  const char* trace_path=std::getenv("TRACE_PATH");
  auto trace_buffer=raft::make_device_vector<unsigned long long,int64_t>(handle_,trace_path?size_t(gridDim)*16:0);
  if(trace_path){RAFT_CUDA_TRY(cudaMemsetAsync(trace_buffer.data_handle(),0,size_t(gridDim)*16*8,stream_));kernelParams.a_rec=trace_buffer.data_handle();}
  stageaudit::mark("pre_search",stream_);
'''
s=s[:idx]+host+s[idx:]
s=s.replace('  // Merge results','  stageaudit::mark("fused_search",stream_);\n  // Merge results',1)
marker='    /* sorted = */ false);\n';idx=s.rindex(marker)+len(marker)
s=s[:idx]+'''  stageaudit::mark("merge",stream_);
  if(trace_path){
    static unsigned seq=0;
    std::vector<unsigned long long> rec(size_t(gridDim)*16);
    RAFT_CUDA_TRY(cudaMemcpyAsync(rec.data(),trace_buffer.data_handle(),rec.size()*8,cudaMemcpyDeviceToHost,stream_));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream_));
    std::string stem=std::string(trace_path)+"_"+std::to_string(seq++);
    std::ofstream f(stem+".rec",std::ios::binary);f.write((char*)rec.data(),rec.size()*8);
    std::ofstream m(stem+".meta");m<<gridDim<<" "<<max_candidates_per_pair<<" "<<num_queries<<" "<<nprobe<<" "<<blockDim<<" "<<split_range_size<<" "<<split_max_blocks_per_pair<<"\\n";
  }
'''+s[idx:]
(r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu').write_text(s)
(r/f'query_trace_{v}.cu').write_text(s)
