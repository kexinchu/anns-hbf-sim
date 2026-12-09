from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-causal-20261119');src=p/'upstream/cpp/src/neighbors';base=src/'ivf_rabitq/gpu_index'
# shared declarations (old experiment fields harmless but remove)
f=base/'searcher_gpu_common.cuh';s=f.read_text();s=s.replace('  unsigned long long* fb_records = nullptr;\n  float* fb_lbs = nullptr;\n  int fb_mode = 0;','')
s=s.replace('struct ComputeInnerProductsKernelParams {','''struct ComputeInnerProductsKernelParams {
 unsigned long long* a_rec=nullptr;
 float* a_threshold_save=nullptr;
 const float* a_frozen=nullptr;
 float* a_dist=nullptr;
 int a_skip=0;
 int a_store=0;
''');f.write_text(s)
f=base/'searcher_gpu_quantize_query.cu';s=f.read_text();s='#include "/home/kexin/gpu-rabitq-causal-20261119/audit.hpp"\n#include <fstream>\n#include <vector>\n'+s
s=s.replace('static constexpr bool kEnableSmallBatchQueryByteLut','''__device__ __forceinline__ unsigned long long atime(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__global__ void audit_empty(){}
static constexpr bool kEnableSmallBatchQueryByteLut''')
start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start);a=s[start:end]
a=a.replace('  float threshold = params.d_threshold[query_idx];','''  float threshold=params.a_frozen?params.a_frozen[block_id]:params.d_threshold[query_idx];
  auto* ar=params.a_rec?params.a_rec+size_t(block_id)*16:nullptr;
  if(tid==0){
    if(params.a_threshold_save)params.a_threshold_save[block_id]=threshold;
    if(ar){ar[0]=atime();unsigned sm;asm("mov.u32 %0, %%smid;":"=r"(sm));ar[8]=sm;ar[9]=query_idx;ar[10]=cluster_idx;ar[12]=range_len;ar[13]=num_threads;}
  }
''')
a=a.replace('  if (candidate_count == 0 && params.pairs_query_major) {','  if(ar && tid==0){ar[1]=atime();ar[11]=candidate_count;}\n  if (candidate_count == 0 && params.pairs_query_major) {')
a=a.replace('      const int num_warps_p2 =','      if(!params.a_skip){\n      const int num_warps_p2 =',1)
a=a.replace('      // Phase 3 (WithEx):','      }\n      if(ar && tid==0)ar[2]=atime();\n      // Phase 3 (WithEx):',1)
a=a.replace('        if (path_a_ip2) {','        if(!params.a_skip){\n        if (path_a_ip2) {',1)
a=a.replace('        for (int round = 0; round < candidates_per_thread; round++) {','        }\n        if(ar && tid==0)ar[3]=atime();\n        for (int round = 0; round < candidates_per_thread; round++) {',1)
a=a.replace('            ex_dist =\n              f_ex_add + q_g_add +\n              f_ex_rescale * (static_cast<float>(1 << params.ex_bits) * ip + ip2 + q_kbxsumq);','''            size_t slot=size_t(block_id)*params.max_candidates_per_pair+(local_vec_idx-range_start);
            ex_dist=params.a_skip?params.a_dist[slot]:f_ex_add+q_g_add+f_ex_rescale*(static_cast<float>(1<<params.ex_bits)*ip+ip2+q_kbxsumq);
            if(params.a_store)params.a_dist[slot]=ex_dist;''')
a=a.replace('        queue.done((uint8_t*)shared_mem_raw_2);','        if(ar && tid==0)ar[4]=atime();\n        queue.done((uint8_t*)shared_mem_raw_2);',1)
# common function exit; early return empty records end filled fallback analyzer
pos=a.rfind('\n}')
a=a[:pos]+'\n  if(ar && tid==0)ar[5]=atime();\n'+a[pos:]
s=s[:start]+a+s[end:]
# setup event stages on host
hoststart=s.index('void SearcherGPU::SearchClusterQueryPairsQuantizeQuery')
idx=s.index('  // query quantize',hoststart);s=s[:idx]+'  stageaudit::mark("input_prep_cleanup",stream_);\n'+s[idx:]
idx=s.index('  auto d_warmup_pairs',hoststart);s=s[:idx]+'  stageaudit::mark("query_quantization",stream_);\n'+s[idx:]
idx=s.index('  // Recalculate shared memory',hoststart);s=s[:idx]+'  stageaudit::mark("seed_and_reorder",stream_);\n'+s[idx:]
idx=s.index('  if (!use_4bit) {',s.index('  kernelParams.ip_variant',hoststart))
launch=r'''
  stageaudit::mark("scan_workspace",stream_);
  const bool diag=std::getenv("REPLAY")!=nullptr;
  const bool wave=std::getenv("WAVE")!=nullptr;
  const bool trace=std::getenv("PHASES")!=nullptr;
  auto arec=raft::make_device_vector<unsigned long long,int64_t>(handle_,(diag||trace)?size_t(gridDim)*16:0);
  auto frozen=raft::make_device_vector<float,int64_t>(handle_,diag?gridDim:0);
  auto cache=raft::make_device_vector<float,int64_t>(handle_,diag?size_t(gridDim)*max_candidates_per_pair:0);
  auto initth=raft::make_device_vector<float,int64_t>(handle_,diag?num_queries:0);
  if(diag)cudaMemcpyAsync(initth.data_handle(),kernelParams.d_threshold,num_queries*4,cudaMemcpyDeviceToDevice,stream_);
  auto reset=[&](){
    cudaMemcpyAsync((void*)kernelParams.d_threshold,initth.data_handle(),num_queries*4,cudaMemcpyDeviceToDevice,stream_);
    cudaMemsetAsync(kernelParams.d_query_write_counters,0,num_queries*4,stream_);
    thrust::fill(thrust::cuda::par.on(stream_),d_topk_dists.data_handle(),d_topk_dists.data_handle()+total_elements,INFINITY);
  };
  auto launch=[&](auto kernel,auto par,bool split){
    if(split && effective_sorted_pairs!=d_sorted_pairs && warmup_clusters>0 && warmup_clusters<nprobe){
      auto first=par;first.num_pairs=num_queries*warmup_clusters;
      kernel<<<first.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(first);
      auto rest=par;rest.num_pairs-=first.num_pairs;rest.d_sorted_pairs+=first.num_pairs;
      size_t skip=size_t(first.num_pairs)*split_max_blocks_per_pair;
      if(rest.a_rec)rest.a_rec+=skip*16;
      if(rest.a_frozen)rest.a_frozen+=skip;
      if(rest.a_threshold_save)rest.a_threshold_save+=skip;
      if(rest.a_dist)rest.a_dist+=skip*max_candidates_per_pair;
      kernel<<<rest.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(rest);
    }else{kernel<<<gridDim,blockDim,shared_mem_size,stream_>>>(par);}
  };
  auto dump=[&](int mode){
    static unsigned serial=0;std::string stem="phases/"+std::to_string(num_queries)+"_"+std::to_string(mode)+"_"+std::to_string(serial++);
    std::vector<unsigned long long> r(size_t(gridDim)*16);
    std::vector<float> d(total_elements);std::vector<PID> ids(total_elements);
    cudaMemcpyAsync(r.data(),arec.data_handle(),r.size()*8,cudaMemcpyDeviceToHost,stream_);
    cudaMemcpyAsync(d.data(),d_topk_dists.data_handle(),d.size()*4,cudaMemcpyDeviceToHost,stream_);
    cudaMemcpyAsync(ids.data(),d_topk_pids.data_handle(),ids.size()*4,cudaMemcpyDeviceToHost,stream_);
    cudaStreamSynchronize(stream_);
    std::ofstream f(stem+".rec",std::ios::binary);f.write((char*)r.data(),r.size()*8);
    std::ofstream g(stem+".dist",std::ios::binary);g.write((char*)d.data(),d.size()*4);
    std::ofstream h(stem+".ids",std::ios::binary);h.write((char*)ids.data(),ids.size()*4);
    std::ofstream m(stem+".meta");m<<num_queries<<" "<<gridDim<<" "<<blockDim<<" "<<shared_mem_size<<" "<<output_slots_per_query<<" "<<dev_props.multiProcessorCount<<" "<<mode<<"\n";
  };
  auto audit_launch=[&](auto kernel){
    if(diag){
      RAFT_EXPECTS(kernelParams.d_query_write_counters!=nullptr,"replay requires reordered pairs");
      auto cap=kernelParams;cap.a_threshold_save=frozen.data_handle();launch(kernel,cap,false);
      auto fixed=kernelParams;fixed.a_frozen=frozen.data_handle();fixed.a_dist=cache.data_handle();fixed.a_store=1;
      reset();launch(kernel,fixed,false);cudaStreamSynchronize(stream_);fixed.a_store=0;
      for(int mode=0;mode<7;mode++){
        for(int rep=-1;rep<10;rep++){
          reset();auto cur=mode<2?kernelParams:fixed;
          cur.a_skip=(mode==4||mode==5);cur.a_rec=nullptr;
          cudaEvent_t b,e;cudaEventCreate(&b);cudaEventCreate(&e);cudaEventRecord(b,stream_);
          if(mode==6)audit_empty<<<1,1,0,stream_>>>();
          launch(kernel,cur,mode==1||mode==3||mode==5);
          cudaEventRecord(e,stream_);cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,b,e);cudaEventDestroy(b);cudaEventDestroy(e);
          printf("REPLAY %zu %d %d %.9f\n",num_queries,mode,rep,ms);
        }
        reset();cudaMemsetAsync(arec.data_handle(),0,size_t(gridDim)*16*8,stream_);
        auto cur=mode<2?kernelParams:fixed;cur.a_skip=(mode==4||mode==5);cur.a_rec=arec.data_handle();
        launch(kernel,cur,mode==1||mode==3||mode==5);dump(mode);
      }
      reset();launch(kernel,kernelParams,wave);
    }else{
      auto cur=kernelParams;
      if(trace){cudaMemsetAsync(arec.data_handle(),0,size_t(gridDim)*16*8,stream_);cur.a_rec=arec.data_handle();}
      launch(kernel,cur,wave);if(trace)dump(wave?1:0);
    }
  };
  stageaudit::mark("diagnostic_setup",stream_);
'''
s=s[:idx]+launch+s[idx:]
# original six launch sites only, exclude launch lambda because formatting differs
s=s.replace('kernel<<<gridDim, blockDim, shared_mem_size, stream_>>>(kernelParams);','audit_launch(kernel);')
s=s.replace('  // Merge results','  stageaudit::mark("fused_search",stream_);\n  // Merge results',1)
idx=s.rindex('    /* sorted = */ false);')+len('    /* sorted = */ false);');s=s[:idx]+'\n  stageaudit::mark("merge",stream_);\n'+s[idx:];f.write_text(s)
# outer pipeline timestamps
f=src/'ivf_rabitq.cu';s=f.read_text();s='#include "/home/kexin/gpu-rabitq-causal-20261119/audit.hpp"\n'+s
s=s.replace('  auto search_mode_to_string =','  stageaudit::mark("rotation",stream);\n  auto search_mode_to_string =',1)
s=s.replace('    searcher.AllocateSearcherSpace(num_centroids, cur_nq);','    searcher.AllocateSearcherSpace(num_centroids, cur_nq);\n    stageaudit::mark("search_context",stream);',1);f.write_text(s)
f=base/'ivf_gpu.cu';s=f.read_text();s='#include "/home/kexin/gpu-rabitq-causal-20261119/audit.hpp"\n'+s
s=s.replace('  // Step 4: select top-nprobe clusters per query.','  stageaudit::mark("centroid_distances",stream_);\n  // Step 4: select top-nprobe clusters per query.',1)
s=s.replace('  // Step 5: build (cluster, query) pairs.','  stageaudit::mark("centroid_selection",stream_);\n  // Step 5: build (cluster, query) pairs.',1)
s=s.replace('  // Step 6: compute query factors','  stageaudit::mark("pair_ordering",stream_);\n  // Step 6: compute query factors',1);f.write_text(s)
# main markers immediately around API and after synchronization, event pools initialized outside timing
f=p/'main.cpp';s=f.read_text();s='#include "audit.hpp"\n'+s
s=s.replace(' int bs=argc>1?', ' stageaudit::init();\n int bs=argc>1?')
s=s.replace(' ivf_rabitq::search(h,sp,index,',' stageaudit::begin();stageaudit::mark("begin",raft::resource::get_cuda_stream(h).value());\n ivf_rabitq::search(h,sp,index,')
s=s.replace(' ck(cudaDeviceSynchronize());}\n double ms=', ' stageaudit::mark("api_return_cleanup",raft::resource::get_cuda_stream(h).value());\n ck(cudaDeviceSynchronize());stageaudit::dump();}\n double ms=')
f.write_text(s)
print('PATCHED')
