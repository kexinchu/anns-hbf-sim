from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119')
s=(r/'query_recheck.cu').read_text().replace('#include <cstdint>','#include <cstdint>\n#include <fstream>\n#include <vector>')
s=s.replace('    kept_count = 0;','    if (params.a_skip) fresh_threshold = threshold;\n    kept_count = 0;',1)
# AtomicAdd has side effects and is retained in both cases; only the consumed value changes.
mark='  candidate_count = kept_count;'
s=s.replace(mark,'''  if(params.a_rec && tid==0){params.a_rec[size_t(block_id)*2]=candidate_count;params.a_rec[size_t(block_id)*2+1]=kept_count;}
'''+mark,1)
marker='  if (!use_4bit) {\n';idx=s.index(marker,s.index('  kernelParams.ip_variant'))
host='''  kernelParams.a_skip = std::getenv("STALE_CONTROL") ? 1 : 0;
  const char* count_path=std::getenv("COUNT_PATH");
  auto count_buffer=raft::make_device_vector<unsigned long long,int64_t>(handle_,count_path?size_t(gridDim)*2:0);
  if(count_path){RAFT_CUDA_TRY(cudaMemsetAsync(count_buffer.data_handle(),0,size_t(gridDim)*2*8,stream_));kernelParams.a_rec=count_buffer.data_handle();}
'''
s=s[:idx]+host+s[idx:]
marker='    /* sorted = */ false);\n';idx=s.rindex(marker)+len(marker)
s=s[:idx]+'''  if(count_path){
    static unsigned seq=0;std::vector<unsigned long long> rec(size_t(gridDim)*2);
    RAFT_CUDA_TRY(cudaMemcpyAsync(rec.data(),count_buffer.data_handle(),rec.size()*8,cudaMemcpyDeviceToHost,stream_));RAFT_CUDA_TRY(cudaStreamSynchronize(stream_));
    std::ofstream f(std::string(count_path)+"_"+std::to_string(seq++)+".count",std::ios::binary);f.write((char*)rec.data(),rec.size()*8);
  }
'''+s[idx:]
(r/'query_control.cu').write_text(s);(r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu').write_text(s)
