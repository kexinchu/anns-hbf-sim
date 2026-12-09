"""Source-only common seed-visited and unique-terminal candidate contract."""
from pathlib import Path
P=Path(__file__).resolve().parent;O=P/'overlay'
def one(s,old,new):
 if new in s:return s
 assert s.count(old)==1,(old,s.count(old));return s.replace(old,new)
p=O/'hyd_task_runner.cu';s=p.read_text()
s=one(s,'#include <numeric>','#include <numeric>\n#include <unordered_set>')
kernel='''  // Seed every query through the same bounded-frontier visited contract.
  // This consumes one beam slot; all path/recall gates must be regenerated.
  static __global__ void bc_initialize_frontier(const int32_t*request,uint32_t*ids,float*dists,Data*ctx,int qcnt,int stride,int chunks,const float*lut,const uint8_t*codes,int pq_offset){
    int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=qcnt)return;int id=request[q];
    float dist=0;for(int j=0;j<chunks;j++)dist+=lut[uint64_t(pq_offset+q)*256*chunks+j*256+codes[uint64_t(id)*chunks+j]];
    ids[uint64_t(q)*stride]=uint32_t(id)|0x80000000u;dists[uint64_t(q)*stride]=dist;
    ctx[q].visited_cnt=0;ctx[q].size=1;
  }
'''
s=one(s,'  static __global__ void copy_page',kernel+'  static __global__ void copy_page')
s=one(s,'  template <class T> void TaskRunner::gpu_search_v2() {','  template <class T> void TaskRunner::gpu_search_v2() {\n    bool initialize_frontier=!request_device_ready_;')
s=one(s,'    merge_data_kernel<<<qcnt, tcnt,','''    if(initialize_frontier){
      bc_initialize_frontier<<<(qcnt+127)/128,128,0,stream>>>(request_t,thrust::raw_pointer_cast(d_neighbors_id.data()),thrust::raw_pointer_cast(d_neighbors_dist.data()),thrust::raw_pointer_cast(d_ctx.data()),qcnt,aligned_ef,pq->device_data.num_chunks,pq->device_data.pq_dists,pq->device_data.compressed_data,stream_offset);
      request_device_ready_=true;
    }
    merge_data_kernel<<<qcnt, tcnt,''')
start=s.index('    if(expanded_scores_dev_){int keep=atoi(getenv("BC_RERANK_R"));',s.index('void TaskRunner::deferred_rerank()'))
end=s.index('    std::vector<int>ids(',start)
new='''    // Preserve expanded.bin as the actual visit trace; canonicalize terminal IDs only.
    std::vector<float> scores;
    if(expanded_scores_dev_){scores.resize(expanded.size());CHECK_CUDA(cudaMemcpy(scores.data(),expanded_scores_dev_,scores.size()*4,cudaMemcpyDeviceToHost));}
    maximum=0;
    for(int q=0;q<qcnt;q++){
      auto base=uint64_t(q)*expanded_cap_;std::unordered_set<int>seen;int unique_count=0;
      for(int j=0;j<counts[q];j++){
        int id=expanded[base+j];if(!seen.insert(id).second)continue;
        expanded[base+unique_count]=id;if(!scores.empty())scores[base+unique_count]=scores[base+j];unique_count++;
      }
      counts[q]=unique_count;
      if(!scores.empty()){
        int keep=atoi(getenv("BC_RERANK_R"));if(keep<topk)throw std::runtime_error("rerank cap below topk");
        int take=std::min(unique_count,keep);std::vector<int>order(unique_count);std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+take,order.end(),[&](int a,int b){float x=scores[base+a],y=scores[base+b];return x<y||(x==y&&a<b);});
        order.resize(take);std::sort(order.begin(),order.end());std::vector<int>chosen(take);
        for(int j=0;j<take;j++)chosen[j]=expanded[base+order[j]];
        std::copy(chosen.begin(),chosen.end(),expanded.begin()+base);counts[q]=take;
      }
      maximum=std::max(maximum,counts[q]);
    }
'''
s=s[:start]+new+s[end:];p.write_text(s)
s=(P/'base/impl/util.cuh').read_text()
s=one(s,'    bool found_flag = false;','''    // Top-k contains unique vector IDs even if bounded navigation revisits a node.
    __syncwarp();
    bool duplicate=false;
    for(int j=lane;j<size;j+=32)duplicate|=(idx[j]==value_idx);
    if(__any_sync(0xffffffff,duplicate))return;
    bool found_flag = false;''')
(O/'impl/util.cuh').write_text(s)
