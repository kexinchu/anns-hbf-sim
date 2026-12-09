"""Add opt-in CUDA event diagnostics to the generated source overlay. Not a test."""
from pathlib import Path
P=Path(__file__).resolve().parent/'overlay'
def one(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
p=P/'bc_gate.hpp';s=p.read_text();s+='\nnamespace gustann { void bc_gpu_event(int cid,const char*stage,float milliseconds); }\n';p.write_text(s)
p=P/'io/mem_io.cpp';s=p.read_text();s=one(s,'std::map<int,NavStats> nav_stats;','std::map<int,NavStats> nav_stats;\nstruct GpuEventStats {double ms=0;uint64_t count=0;};\nstd::map<int,std::map<std::string,GpuEventStats>> gpu_events;')
s=one(s,'void bc_gate_begin_run(int rep){','void bc_gpu_event(int cid,const char*stage,float ms){std::lock_guard<std::mutex>l(mu);auto&z=gpu_events[repetition][stage];z.ms+=ms;z.count++;}\nvoid bc_gate_begin_run(int rep){')
s=one(s,'algorithm>envu("BC_DEVICE_BUDGET",8ULL<<30)','algorithm>envu("BC_DEVICE_BUDGET_BYTES",envu("BC_DEVICE_BUDGET",8ULL<<30))')
s=one(s,'contexts.clear();nav_stats.clear();','contexts.clear();nav_stats.clear();gpu_events.clear();')
s=one(s,'  if(const char*path=getenv("BC_NAV_STATS")){','''  if(const char*path=getenv("BC_GPU_EVENT_STATS")){
   std::ofstream f(path);f<<"{\\\"scope\\\":\\\"CUDA event spans; stage sums across contexts can overlap and are not GPU active-time unions\\\",\\\"repetitions\\\":[";bool first_rep=true;
   for(const auto&rep:gpu_events){if(!first_rep)f<<',';first_rep=false;f<<"{\\\"rep\\\":"<<rep.first<<",\\\"stages\\\":{";bool first_stage=true;
    for(const auto&item:rep.second){if(!first_stage)f<<',';first_stage=false;f<<'"'<<item.first<<"\\\":{\\\"sum_ms\\\":"<<item.second.ms<<",\\\"intervals\\\":"<<item.second.count<<'}';}f<<"}}";}f<<"]}\\n";
  }
  if(const char*path=getenv("BC_NAV_STATS")){''');p.write_text(s)
p=P/'hyd_task_runner.cuh';s=p.read_text();s=one(s,'    std::future<void> refine_future_;','''    std::future<void> refine_future_;
    bool gpu_events_enabled_=false;
    cudaEvent_t evt_init_input_=nullptr,evt_init_ready_=nullptr,evt_init_done_=nullptr;
    cudaEvent_t evt_landing_=nullptr,evt_ready_=nullptr,evt_compute_=nullptr,evt_feedback_=nullptr;
    void collect_init_gpu_events();
    void collect_navigation_gpu_events();''');p.write_text(s)
p=P/'hyd_task_runner.cu';s=p.read_text()
s=one(s,'  void TaskRunner::init_query(','''  void TaskRunner::collect_init_gpu_events(){
    if(!gpu_events_enabled_)return;float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms,evt_init_input_,evt_init_ready_));bc_gpu_event(cid,"query_input_ms",ms);
    CHECK_CUDA(cudaEventElapsedTime(&ms,evt_init_ready_,evt_init_done_));bc_gpu_event(cid,"query_pq_and_entry_ms",ms);
  }
  void TaskRunner::collect_navigation_gpu_events(){
    if(!gpu_events_enabled_)return;float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms,evt_landing_,evt_ready_));bc_gpu_event(cid,"navigation_payload_landing_ms",ms);
    CHECK_CUDA(cudaEventElapsedTime(&ms,evt_ready_,evt_compute_));bc_gpu_event(cid,"navigation_ready_compute_ms",ms);
    CHECK_CUDA(cudaEventElapsedTime(&ms,evt_compute_,evt_feedback_));bc_gpu_event(cid,"navigation_request_feedback_ms",ms);
  }
  void TaskRunner::init_query(''')
s=one(s,'    CHECK_CUDA(cudaMemsetAsync(d_found_cnt,','    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_input_,stream));\n    CHECK_CUDA(cudaMemsetAsync(d_found_cnt,')
s=one(s,'    init_search<<<qcnt, 64, 0, stream>>>','    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_ready_,stream));\n    init_search<<<qcnt, 64, 0, stream>>>')
s=one(s,'          thrust::raw_pointer_cast(d_neighbors_dist.data()));\n      ','          thrust::raw_pointer_cast(d_neighbors_dist.data()));\n      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_done_,stream));\n      ')
s=one(s,'    } else {\n        \n      for (int j = 0; j < qcnt; j++) {','    } else {\n      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_done_,stream));\n      for (int j = 0; j < qcnt; j++) {')
s=one(s,'    if(!bc_split_adjacency())copy_page<<<','    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_landing_,stream));\n    if(!bc_split_adjacency())copy_page<<<')
s=one(s,'    if(expanded_dev_&&!bc_deferred_refine())bc_record_expanded','    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_ready_,stream));\n    if(expanded_dev_&&!bc_deferred_refine())bc_record_expanded')
s=one(s,'#ifdef COPY_DATA\n    CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));\n#endif','''    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_compute_,stream));
#ifdef COPY_DATA
    CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));
#endif
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_feedback_,stream));''')
s=one(s,'        if (state == Q_INIT) {','        if (state == Q_INIT) {\n          collect_init_gpu_events();')
s=one(s,'        } else if (state == Q_GPU) {','        } else if (state == Q_GPU) {\n          collect_navigation_gpu_events();')
s=one(s,'    CHECK_CUDA(cudaStreamCreate(&stream));','''    CHECK_CUDA(cudaStreamCreate(&stream));
    gpu_events_enabled_=getenv("BC_GPU_EVENTS")&&std::string(getenv("BC_GPU_EVENTS"))!="0";
#ifndef COPY_DATA
    if(gpu_events_enabled_)throw std::runtime_error("data-ready event diagnostics require COPY_DATA");
#endif
    if(gpu_events_enabled_){
      CHECK_CUDA(cudaEventCreate(&evt_init_input_));CHECK_CUDA(cudaEventCreate(&evt_init_ready_));CHECK_CUDA(cudaEventCreate(&evt_init_done_));
      CHECK_CUDA(cudaEventCreate(&evt_landing_));CHECK_CUDA(cudaEventCreate(&evt_ready_));CHECK_CUDA(cudaEventCreate(&evt_compute_));CHECK_CUDA(cudaEventCreate(&evt_feedback_));
    }''')
s=one(s,'      if(misses)CHECK_CUDA(cudaMemcpyAsync(refine_dev_,','      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_landing_,stream));\n      if(misses)CHECK_CUDA(cudaMemcpyAsync(refine_dev_,')
s=one(s,'      bc_refine_distance<<<','      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_ready_,stream));\n      bc_refine_distance<<<')
s=one(s,'      CHECK_CUDA(cudaStreamSynchronize(stream));bc_gate_observe(cid,"gpu_consume_completion_observed");','''      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_compute_,stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      if(gpu_events_enabled_){float ms;CHECK_CUDA(cudaEventElapsedTime(&ms,evt_landing_,evt_ready_));bc_gpu_event(cid,"terminal_payload_and_metadata_landing_ms",ms);CHECK_CUDA(cudaEventElapsedTime(&ms,evt_ready_,evt_compute_));bc_gpu_event(cid,"terminal_ready_compute_ms",ms);}
      bc_gate_observe(cid,"gpu_consume_completion_observed");''')
s=one(s,'    if(refine_future_.valid())refine_future_.wait();','''    if(refine_future_.valid())refine_future_.wait();
    if(stream)CHECK_CUDA(cudaStreamSynchronize(stream));
    if(gpu_events_enabled_){cudaEventDestroy(evt_init_input_);cudaEventDestroy(evt_init_ready_);cudaEventDestroy(evt_init_done_);cudaEventDestroy(evt_landing_);cudaEventDestroy(evt_ready_);cudaEventDestroy(evt_compute_);cudaEventDestroy(evt_feedback_);}''')
p.write_text(s)
