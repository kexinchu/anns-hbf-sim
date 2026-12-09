#include "hyd_task_runner.cuh"
#include "bc_gate.hpp"
#include <unordered_map>
#include <numeric>
#include <unordered_set>
#include <stdexcept>


#include "impl/util.cuh"
#include "impl/nav.cuh"
#include "impl/pq.cuh"

#include "impl/hyd_search_v1.cuh"
#include "impl/hyd_search_v2.cuh"



namespace gustann {
#include "split_kernels.inc"

  static __global__ void init_search(float* qdata, PQSearchData* pq_data, int stream_offset, int dim) {
    pq_data->init_query(qdata + blockIdx.x * dim, stream_offset);
  }
  
  // Seed every query through the same bounded-frontier visited contract.
  // This consumes one beam slot; all path/recall gates must be regenerated.
  static __global__ void bc_initialize_frontier(const int32_t*request,uint32_t*ids,float*dists,Data*ctx,int qcnt,int stride,int chunks,const float*lut,const uint8_t*codes,int pq_offset){
    int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=qcnt)return;int id=request[q];
    float dist=0;for(int j=0;j<chunks;j++)dist+=lut[uint64_t(pq_offset+q)*256*chunks+j*256+codes[uint64_t(id)*chunks+j]];
    ids[uint64_t(q)*stride]=uint32_t(id)|0x80000000u;dists[uint64_t(q)*stride]=dist;
    ctx[q].visited_cnt=0;ctx[q].size=1;
  }
  static __global__ void copy_page(uint8_t* dest, uint8_t* src, int32_t* request, const int data_len, const int data_cnt, const int32_t* cache_map, const uint8_t* cache_data,const int32_t*adj_cache_map) {
    int tid = threadIdx.x;
    assert(data_len % 4 == 0);
    
    
    int x = request[blockIdx.x];
    if (x == -1 || (adj_cache_map && adj_cache_map[x]>=0)) return;
    uint32_t* local_dest = (uint32_t*)(dest + blockIdx.x * PAGE_SIZE);
    const uint32_t* local_src = (const uint32_t*)(cache_map && cache_map[x]>=0 ? cache_data + uint64_t(cache_map[x])*PAGE_SIZE : src + blockIdx.x * PAGE_SIZE);
    int len = PAGE_SIZE / 4;
    int offset = 0;
    for (int i = tid; i < len; i += blockDim.x) {
      local_dest[i + offset] = local_src[i + offset];
    }
  }

  void TaskRunner::collect_init_gpu_events(){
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
  void TaskRunner::init_query(const float* qdata, int _qcnt, int* _nns, float* _dis, int *_found_cnt, int *_start_pt, int query_base) {
    request_device_ready_=false;
    query_base_=query_base;bc_phase(cid,query_base,_qcnt,"query_batch_start");
    bc_gate_query_start(cid, query_base, _qcnt);
    time_init_issue -= elapsed();
    latency -= elapsed();
    cnt_query++;
    qcnt = _qcnt;
    nns = _nns;
    distances = _dis;
    found_cnt = _found_cnt;

    round = 0;
    start_pt = _start_pt;

      
    //thrust::fill(d_found_cnt.begin(), d_found_cnt.end(), 0);
    //thrust::copy(qdata, qdata + qcnt * num_dims, d_qdata.begin());
    //thrust::fill()
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if(expanded_count_dev_)CHECK_CUDA(cudaMemsetAsync(expanded_count_dev_,0,mini_batch*4,stream));
    time_gpu -= elapsed();
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_input_,stream));
    CHECK_CUDA(cudaMemsetAsync(d_found_cnt,
                               0, sizeof(int) * qcnt, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_qdata,
                               qdata, sizeof(float) * qcnt * num_dims,
                               cudaMemcpyHostToDevice, stream));
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_ready_,stream));
    init_search<<<qcnt, 64, 0, stream>>>
      (d_qdata,
       pq->get_device_ptr(),
       stream_offset, num_dims);
    if (nav_graph) {
      int init_ef = std::min(ef_search, 5);
      int dim = nav_graph->data_len;

      get_entry_kernel(data_type)<<<(qcnt + 1) / 2, 64, 0, stream>>>(
          d_qdata, nav_graph->data_dev, nav_graph->graph_dev, qcnt,
          nav_graph->num_node, dim, nav_graph->max_m, init_ef, nav_graph->start,
          request, thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()));
      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_done_,stream));
      
      
    } else {
      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_init_done_,stream));
      for (int j = 0; j < qcnt; j++) {
#ifdef CACHE_START
        request[j] = start_pt[j] == -1 ? enter_point : start_pt[j];
#else
        //read_page(enter_point_, local_buf + PAGE_SIZE * j);
        memcpy(buffer + PAGE_SIZE * j, starter, PAGE_SIZE);
        //CHECK_CUDA(cudaMemcpyAsync(buffer + PAGE_SIZE * j, starter,
        //                           PAGE_SIZE, cudaMemcpyHostToHost,
        //                           stream));
        request[j] = enter_point;
#endif
      }
    }

    state = Q_INIT;
    time_init_issue += elapsed();
  }

  void TaskRunner::finish_query() {
    time_fin_issue -= elapsed();
    if(bc_deferred_refine()&&getenv("BC_ASYNC_REFINE")){
      refine_future_=std::async(std::launch::async,[this]{
        bind_core(23+2*cid);
        deferred_rerank();
        CHECK_CUDA(cudaMemcpyAsync(nns,d_nns,qcnt*topk*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CHECK_CUDA(cudaMemcpyAsync(distances,d_distances,qcnt*topk*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CHECK_CUDA(cudaMemcpyAsync(found_cnt,d_found_cnt,qcnt*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
      });state=Q_DEFERRED;time_fin_issue+=elapsed();return;
    }
    if(bc_deferred_refine())deferred_rerank();
    else if(expanded_dev_){CHECK_CUDA(cudaStreamSynchronize(stream));std::vector<int>counts(qcnt),ids(uint64_t(qcnt)*expanded_cap_);CHECK_CUDA(cudaMemcpy(counts.data(),expanded_count_dev_,qcnt*4,cudaMemcpyDeviceToHost));CHECK_CUDA(cudaMemcpy(ids.data(),expanded_dev_,ids.size()*4,cudaMemcpyDeviceToHost));for(int q=0;q<qcnt;q++){if(counts[q]>expanded_cap_)throw std::runtime_error("expanded capacity");bc_dump_expanded(cid,query_base_+q,ids.data()+uint64_t(q)*expanded_cap_,counts[q]);}}
#if 1
    //std::vector<int64_t> acc_visited_cnt(mini_batch);
    //thrust::copy(d_acc_visited_cnt.begin(), d_acc_visited_cnt.end(), acc_visited_cnt.begin());
    //thrust::copy(d_nns.begin(), d_nns.begin() + qcnt * topk, nns);
    //thrust::copy(d_distances.begin(), d_distances.begin() + qcnt * topk, distances);
    //thrust::copy(d_found_cnt.begin(), d_found_cnt.begin() + qcnt, found_cnt);
    CHECK_CUDA(cudaMemcpyAsync(nns, d_nns,
                               qcnt * topk * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(distances, d_distances,
                               qcnt * topk * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(found_cnt, d_found_cnt,
                               qcnt * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
#endif
    //CHECK_CUDA(cudaStreamSynchronize(stream));
    state = Q_RES;
    time_fin_issue += elapsed();
  }

  template <class T>
  void TaskRunner::gpu_search_v1() {
    // VERSION A
    get_pq_dist_kernel<<<qcnt, tcnt, 0, stream>>>
      (buffer, request,
       thrust::raw_pointer_cast(d_tmp_dist.data()),
       thrust::raw_pointer_cast(d_tmp_id.data()),
       pq->get_device_ptr(),
       nodes_per_page_, node_size_, data_size_,
       stream_offset, max_m0
      );
    //DEBUG("XXXX {}", i);
    update_kernel<T><<<(qcnt + 1) / 2, 64, 0, stream>>>
      (d_qdata,
       buffer, request,
       thrust::raw_pointer_cast(d_tmp_dist.data()),
       thrust::raw_pointer_cast(d_tmp_id.data()),
       num_data, num_dims, max_m0, ef_search, 
       topk,
       d_nns,
       d_distances,
       d_found_cnt,
       thrust::raw_pointer_cast(d_acc_visited_cnt.data()),
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       nodes_per_page_, node_size_, data_size_,
       thrust::raw_pointer_cast(d_ctx.data()), qcnt
      );
  }

  template <class T> void TaskRunner::gpu_search_v2() {
    bool initialize_frontier=!request_device_ready_;
#ifdef COPY_DATA
    
    //CHECK_CUDA(cudaMemcpyAsync(buffer_dev, buffer, PAGE_SIZE * qcnt, cudaMemcpyDefault, stream));
    if(!bc_deferred_refine()||!request_device_ready_)CHECK_CUDA(cudaMemcpyAsync(request_dev, request, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));
    request_device_ready_=true;
    /*
      for (int i = 0; i < qcnt; i++) {
      if (request[i] != -1) {
      CHECK_CUDA(cudaMemcpyAsync(buffer_dev + PAGE_SIZE * i, buffer + PAGE_SIZE * i, PAGE_SIZE, cudaMemcpyDefault, stream));
      }
      }p
    */
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_landing_,stream));
    if(!bc_split_adjacency())copy_page<<<qcnt, 32, 0, stream>>>(buffer_dev, buffer, request_dev, node_size_, nodes_per_page_, bc_raw_packed()?nullptr:bc_cache_mapping_device(), bc_cache_pages_device(),bc_adjacency_cache_mapping_device());
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_ready_,stream));
    if(expanded_dev_&&!bc_deferred_refine())bc_record_expanded<<<qcnt,1,0,stream>>>(request_dev,expanded_dev_,expanded_count_dev_,expanded_cap_);
    uint8_t* buffer_t = buffer_dev; // Overwriting `buffer` below
    int32_t* request_t = request_dev;
#else
    uint8_t* buffer_t = buffer;
    int32_t* request_t = request;
    
#endif    
    //printf("!!!!!\n");
    if(initialize_frontier){
      bc_initialize_frontier<<<(qcnt+127)/128,128,0,stream>>>(request_t,thrust::raw_pointer_cast(d_neighbors_id.data()),thrust::raw_pointer_cast(d_neighbors_dist.data()),thrust::raw_pointer_cast(d_ctx.data()),qcnt,aligned_ef,pq->device_data.num_chunks,pq->device_data.pq_dists,pq->device_data.compressed_data,stream_offset);
      request_device_ready_=true;
    }
    merge_data_kernel<<<qcnt, tcnt,
      ((sizeof(int) * 3 + sizeof(float) * 2) * (ef_search + max_m0)
       //+ ((pq->get_data().num_chunks + 1) * max_m0)
      ), stream>>>
      (buffer_t, request_t,
       pq->device_data.num_chunks, pq->device_data.pq_dists, pq->device_data.compressed_data,
       nodes_per_page_, node_size_, data_size_,
       stream_offset, max_m0, ef_search,
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       thrust::raw_pointer_cast(d_ctx.data()),bc_split_adjacency(),bc_split_stride(),bc_adjacency_cache_mapping_device(),bc_adjacency_cache_rows_device());

    unify_kernel<T><<<(qcnt + 1 / 2), 64, 0, stream>>>
      (d_qdata, buffer_t, request_t,
       num_dims, max_m0, ef_search, topk,
       d_nns, d_distances, d_found_cnt,
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       nodes_per_page_, node_size_, data_size_,
       thrust::raw_pointer_cast(d_ctx.data()), qcnt, bc_deferred_refine()?expanded_dev_:nullptr,expanded_count_dev_,expanded_cap_,expanded_scores_dev_,pq->device_data.num_chunks,pq->device_data.pq_dists,pq->device_data.compressed_data,stream_offset
      );
    
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_compute_,stream));
#ifdef COPY_DATA
    CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));
#endif
    if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_feedback_,stream));
    
  }
  void TaskRunner::submit_gpu() {
    bc_gate_observe(cid, "gpu_consume_submitted");
    time_gpu_issue -= elapsed();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    time_gpu -= elapsed();
#define gpu_search gpu_search_v2 // Some tricks

    if (data_type == UINT8) {
      gpu_search<uint8_t>();
    } else if (data_type == FLOAT) {
      gpu_search<float>();
    } else {
      ERROR("Invalid Data Type!");
      exit(-1);
    }

    
#undef gpu_search

    state = Q_GPU;
    time_gpu_issue += elapsed();
  }

  void TaskRunner::submit_ssd() {
    time_ssd_issue -= elapsed();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    //DEBUG("YYYY {}", i);
    bool finished = true;
    time_ssd -= elapsed();
      
    /*
      for (int j = 0; j < qcnt; j++) {
      if (local_req[j] != -1) {
      finished = false;
      read_page(local_req[j], local_buf + PAGE_SIZE * j);
      num_reads++;
      }
      }
    */
#ifdef LOAD_PROBE
    std::vector<int> ssd_cnt(sample_ssd);
#endif
    std::vector<std::pair<int, void*>> pages;
    for (int j = 0; j < qcnt; j++) {
      //request[j] = rand_r(&seed) % num_data; /// !!! REMOVE !!! ///
      if (request[j] != -1) {
        //printf("%d\n", request[j]);
        if (!(request[j] >= 0 && request[j] < num_data)) {
          fprintf(stderr, "invalid_navigation_request state=%d round=%d context=%d query_local=%d pivot=%d node=%d num_data=%d\n", int(state),round,cid,query_base_+j,nav_graph!=nullptr,request[j],num_data);
          throw std::runtime_error("invalid navigation request; see stage diagnostics");
        }
        //printf("%d %d ", j, request[j]);
        finished = false;
        int blockid = request[j] / nodes_per_page_;
        pages.emplace_back(blockid, buffer + PAGE_SIZE * j);
        num_reads++;
#ifdef LOAD_PROBE
        int ssd = blockid % sample_ssd;
        ssd_cnt[ssd]++;
        freq[{round, request[j]}]++;
#endif
      }
    }
    //printf("\n");
    //printf("F %d\n", finished);
    //printf("%d\n", qcnt);
    //uring.read_pages(threadid, pages);

    bc_nav_round(cid,query_base_,qcnt,round,request);
    if(!bc_split_adjacency())loader->submit_task(pages, tid, cid);

#ifdef LOAD_PROBE
    std::sort(ssd_cnt.begin(), ssd_cnt.end());
    int sum = std::accumulate(ssd_cnt.begin(), ssd_cnt.end(), 0);
    if (round == ssd_overall.size()) {
      ssd_overall.push_back(std::vector<double>(sample_ssd));
    }
    if (sum != 0) {
      for (int i = 0; i < sample_ssd; i++) {
        ssd_overall[round][i] += 1. * ssd_cnt[i] / sum;
        //printf("%lf %d %d\n", ssd_overall[round][i], ssd_cnt[i], sum);
      }
    }
#endif

    if (++round == 6) {       
      for (int j = 0; j < qcnt; j++) {
        if (start_pt[j] == -1) start_pt[j] = request[j];
      }
    }
    if (finished) {
      time_ssd += elapsed();
      finish_query();
      //printf("FIN\n");
    } else {
      state = Q_SSD;
    }
    time_ssd_issue += elapsed();
  }

  bool TaskRunner::update_state() {
    switch(state) {
    case Q_INIT:
    case Q_GPU:
    case Q_RES: {
      auto err = cudaStreamQuery(stream);
      if (err == cudaSuccess) {
        if (state == Q_INIT) {
          collect_init_gpu_events();
          time_gpu += elapsed();

          if (nav_graph) {
            for(int j=0;j<qcnt;j++){
              if(request[j]<0||request[j]>=nav_graph->num_node){
                fprintf(stderr,"invalid_pivot_local_entry state=%d round=%d context=%d query_local=%d entry=%d pivot_nodes=%d\n",int(state),round,cid,query_base_+j,request[j],nav_graph->num_node);
                throw std::runtime_error("pivot kernel returned out-of-range local entry");
              }
              if(getenv("BC_DEBUG_ENTRY"))fprintf(stderr,"pivot_local_entry context=%d query_local=%d entry=%d\n",cid,query_base_+j,request[j]);
            }
            nav_graph->translate(request, qcnt);
            for(int j=0;j<qcnt;j++){
              if(request[j]<0||request[j]>=num_data){
                fprintf(stderr,"invalid_pivot_global_entry context=%d query_local=%d entry=%d num_data=%d\n",cid,query_base_+j,request[j],num_data);
                throw std::runtime_error("pivot mapping returned out-of-range global entry");
              }
              if(getenv("BC_DEBUG_ENTRY"))fprintf(stderr,"pivot_global_entry context=%d query_local=%d entry=%d\n",cid,query_base_+j,request[j]);
            }
            submit_ssd();
          } else {
#ifdef CACHE_START
            submit_ssd();
#else
            submit_gpu();
#endif
          }
        } else if (state == Q_GPU) {
          collect_navigation_gpu_events();
          bc_gate_observe(cid, "gpu_consume_completion_observed");
          //printf("!!!! GPU->SSD\n");
          time_gpu += elapsed();
          submit_ssd();
        } else {
          //printf("!!!!!\n");
          bc_phase(cid,query_base_,qcnt,"query_batch_complete_observed");
          latency += elapsed();
          state = Q_FIN;
          return true;
        }
      } else if (err == cudaErrorNotReady) {
        //printf("Wait!\n");
      } else {
        CHECK_CUDA(err);
      }
      break;
    }
    case Q_DEFERRED: {
      if(refine_future_.wait_for(std::chrono::seconds(0))==std::future_status::ready){refine_future_.get();bc_phase(cid,query_base_,qcnt,"query_batch_complete_observed");latency+=elapsed();state=Q_FIN;return true;}break;
    }
    case Q_SSD: {
      bool ready = bc_split_adjacency() || loader->poll_task(cid);
      if (ready) {

        //printf("!!!! SSD->GPU \n");
        time_ssd += elapsed();
        submit_gpu();
      }
      break;
    }
    case Q_FIN: {
      return true;
    }
    }
    return false;
  }

  TaskRunner::TaskRunner(int _tid, int _cid, int _mini_batch, int _num_dims,
                         int _topk, int64_t _num_data, int _max_m0,
                         int _ef_search, int _enter_point, uint8_t *_starter,
                         PQSearch *_pq, int nodes_per_page, int node_size,
                         int data_size, DataType data_type_,
                         std::shared_ptr<IndexLoader> _loader,
                         NavGraph* _nav) {

    tid = _tid;
    cid = _cid;
    mini_batch = _mini_batch;
    stream_offset = cid * mini_batch;
      
    num_dims = _num_dims;
    topk = _topk;
    num_data = _num_data;
    max_m0 = _max_m0;
    ef_search = _ef_search;
    aligned_ef = (ef_search + max_m0 + 31) / 32 * 32; // MODIFIED IN VERSION B
    starter = _starter;
    enter_point = _enter_point;

    nodes_per_page_ = nodes_per_page;
    node_size_ = node_size;
    data_size_ = data_size;
    data_type = data_type_;
    loader = _loader;

    nav_graph = _nav;
    pq = _pq;

    tcnt = (max_m0 + 31) / 32 * 32;

    state = Q_FIN;

    num_reads = 0;
    time_gpu = 0;
    time_ssd = 0;
    latency = 0;
    cnt_query = 0;

    seed = tid * 100000 + cid;
      
    CHECK_CUDA(cudaStreamCreate(&stream));
    gpu_events_enabled_=getenv("BC_GPU_EVENTS")&&std::string(getenv("BC_GPU_EVENTS"))!="0";
#ifndef COPY_DATA
    if(gpu_events_enabled_)throw std::runtime_error("data-ready event diagnostics require COPY_DATA");
#endif
    if(gpu_events_enabled_){
      CHECK_CUDA(cudaEventCreate(&evt_init_input_));CHECK_CUDA(cudaEventCreate(&evt_init_ready_));CHECK_CUDA(cudaEventCreate(&evt_init_done_));
      CHECK_CUDA(cudaEventCreate(&evt_landing_));CHECK_CUDA(cudaEventCreate(&evt_ready_));CHECK_CUDA(cudaEventCreate(&evt_compute_));CHECK_CUDA(cudaEventCreate(&evt_feedback_));
    }
#ifdef MEM_PROFILE
    size_t free_mem, tot_mem;
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    printf("Now %lf/%lf B free mem\n",
           1.0 * free_mem, 1.0 * tot_mem );
#endif
    //CHECK_CUDA(cudaMallocHost(&buffer, sizeof(uint8_t) * PAGE_SIZE * mini_batch));


    buffer = loader->create_buffer((int64_t)PAGE_SIZE * mini_batch);
      
    CHECK_CUDA(cudaHostRegister(buffer, sizeof(uint8_t) * PAGE_SIZE * mini_batch, cudaHostRegisterDefault));
#ifdef COPY_DATA
    CHECK_CUDA(cudaMalloc(&buffer_dev, PAGE_SIZE * mini_batch));
    CHECK_CUDA(cudaMalloc(&request_dev, sizeof(int32_t) * mini_batch));
#else
      
#endif

    CHECK_CUDA(cudaMallocHost(&request, sizeof(int32_t) * mini_batch));
    CHECK_CUDA(cudaMalloc(&d_qdata, sizeof(float) * mini_batch * num_dims));
    CHECK_CUDA(cudaMalloc(&d_nns, sizeof(int) * mini_batch * topk));
    CHECK_CUDA(cudaMalloc(&d_distances, sizeof(float) * mini_batch * topk));
    CHECK_CUDA(cudaMalloc(&d_found_cnt, sizeof(int) * mini_batch));
    d_tmp_dist.resize(mini_batch * max_m0);
    d_tmp_id.resize(mini_batch * max_m0);
    d_acc_visited_cnt.resize(mini_batch, 0);
    d_neighbors_id.resize(aligned_ef * mini_batch);
    d_neighbors_dist.resize(aligned_ef * mini_batch);
    d_ctx.resize(mini_batch, (Data){0, 0});
    if(bc_deferred_refine()||getenv("BC_RECORD_EXPANDED")){
      expanded_cap_=getenv("BC_EXPANDED_CAP")?atoi(getenv("BC_EXPANDED_CAP")):8192;
      refine_width_=std::max(1,16384/mini_batch);
      if(getenv("BC_RERANK_R"))refine_width_=std::min(refine_width_,atoi(getenv("BC_RERANK_R")));
      CHECK_CUDA(cudaMalloc(&expanded_dev_,uint64_t(mini_batch)*expanded_cap_*4));CHECK_CUDA(cudaMalloc(&expanded_count_dev_,mini_batch*4));
    }
    if(bc_deferred_refine()){
      if(getenv("BC_RERANK_R"))CHECK_CUDA(cudaMalloc(&expanded_scores_dev_,uint64_t(mini_batch)*expanded_cap_*4));
      uint64_t capacity=uint64_t(mini_batch)*refine_width_;
      CHECK_CUDA(cudaMallocHost(&refine_host_,capacity*4096));CHECK_CUDA(cudaMalloc(&refine_dev_,capacity*4096));
      CHECK_CUDA(cudaMalloc(&refine_ids_dev_,capacity*4));CHECK_CUDA(cudaMalloc(&refine_slots_dev_,capacity*4));CHECK_CUDA(cudaMalloc(&refine_dist_dev_,capacity*4));
    }
#ifdef MEM_PROFILE
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    printf("Now %lf/%lf B free mem\n",
           1.0 * free_mem, 1.0 * tot_mem );
#endif
  }

  void TaskRunner::deferred_rerank(){
    bc_phase(cid,query_base_,qcnt,"navigation_complete_observed");
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<int>counts(qcnt),expanded(uint64_t(qcnt)*expanded_cap_);
    CHECK_CUDA(cudaMemcpy(counts.data(),expanded_count_dev_,qcnt*4,cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(expanded.data(),expanded_dev_,expanded.size()*4,cudaMemcpyDeviceToHost));
    int maximum=0;for(int q=0;q<qcnt;q++){if(counts[q]>expanded_cap_)throw std::runtime_error("expanded capacity exceeded");maximum=std::max(maximum,counts[q]);bc_dump_expanded(cid,query_base_+q,expanded.data()+uint64_t(q)*expanded_cap_,counts[q]);}
    // Preserve expanded.bin as the actual visit trace; canonicalize terminal IDs only.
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
    std::vector<int>ids(uint64_t(qcnt)*refine_width_,-1),slots(ids.size(),0);
    bc_phase(cid,query_base_,qcnt,"deferred_raw_begin");
    for(int start=0;start<maximum;start+=refine_width_){
      bc_raw_batch_begin(cid);
      std::unordered_map<int,int> unique;int misses=0;const int*cm=bc_cache_mapping_host();
      for(int q=0;q<qcnt;q++)for(int j=0;j<refine_width_;j++){uint64_t pos=uint64_t(q)*refine_width_+j;int id=start+j<counts[q]?expanded[uint64_t(q)*expanded_cap_+start+j]:-1;ids[pos]=id;slots[pos]=0;if(id<0)continue;
        if(cm&&cm[id]>=0){bc_raw_copy(cid,query_base_+q,id,refine_host_);continue;}
        int key=bc_raw_packed()?id/2:id;auto it=unique.find(key);if(it!=unique.end()){slots[pos]=it->second;continue;}
        slots[pos]=misses;unique[key]=misses;bc_raw_copy(cid,query_base_+q,id,refine_host_+uint64_t(misses++)*4096);
      }
      bc_raw_visibility(cid);bc_gate_observe(cid,"gpu_consume_submitted");
      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_landing_,stream));
      if(misses)CHECK_CUDA(cudaMemcpyAsync(refine_dev_,refine_host_,uint64_t(misses)*4096,cudaMemcpyHostToDevice,stream));
      CHECK_CUDA(cudaMemcpyAsync(refine_ids_dev_,ids.data(),ids.size()*4,cudaMemcpyHostToDevice,stream));
      CHECK_CUDA(cudaMemcpyAsync(refine_slots_dev_,slots.data(),slots.size()*4,cudaMemcpyHostToDevice,stream));
      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_ready_,stream));
      bc_refine_distance<<<(ids.size()+3)/4,128,0,stream>>>(refine_dev_,refine_ids_dev_,refine_slots_dev_,bc_cache_mapping_device(),bc_cache_pages_device(),d_qdata,refine_dist_dev_,ids.size(),refine_width_,num_dims,bc_raw_packed());
      bc_refine_topk<<<(qcnt+3)/4,128,0,stream>>>(refine_ids_dev_,refine_dist_dev_,d_nns,d_distances,d_found_cnt,qcnt,refine_width_,topk);
      if(gpu_events_enabled_)CHECK_CUDA(cudaEventRecord(evt_compute_,stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      if(gpu_events_enabled_){float ms;CHECK_CUDA(cudaEventElapsedTime(&ms,evt_landing_,evt_ready_));bc_gpu_event(cid,"terminal_payload_and_metadata_landing_ms",ms);CHECK_CUDA(cudaEventElapsedTime(&ms,evt_ready_,evt_compute_));bc_gpu_event(cid,"terminal_ready_compute_ms",ms);}
      bc_gate_observe(cid,"gpu_consume_completion_observed");
    }
    bc_phase(cid,query_base_,qcnt,"deferred_raw_complete_observed");
  }

  TaskRunner::~TaskRunner() {
    if(refine_future_.valid())refine_future_.wait();
    if(stream)CHECK_CUDA(cudaStreamSynchronize(stream));
    if(gpu_events_enabled_){cudaEventDestroy(evt_init_input_);cudaEventDestroy(evt_init_ready_);cudaEventDestroy(evt_init_done_);cudaEventDestroy(evt_landing_);cudaEventDestroy(evt_ready_);cudaEventDestroy(evt_compute_);cudaEventDestroy(evt_feedback_);}
    if(expanded_scores_dev_)cudaFree(expanded_scores_dev_);
    if(expanded_dev_)cudaFree(expanded_dev_);if(expanded_count_dev_)cudaFree(expanded_count_dev_);
    if(refine_host_)cudaFreeHost(refine_host_);if(refine_dev_)cudaFree(refine_dev_);if(refine_ids_dev_)cudaFree(refine_ids_dev_);if(refine_slots_dev_)cudaFree(refine_slots_dev_);if(refine_dist_dev_)cudaFree(refine_dist_dev_);
    if (stream) {
      CHECK_CUDA(cudaStreamSynchronize(stream));
    }

#ifdef COPY_DATA
    if (buffer_dev) {
      CHECK_CUDA(cudaFree(buffer_dev));
    }
    if (request_dev) {
      CHECK_CUDA(cudaFree(request_dev));
    }
#endif

    if (d_qdata) {
      CHECK_CUDA(cudaFree(d_qdata));
    }
    if (d_nns) {
      CHECK_CUDA(cudaFree(d_nns));
    }
    if (d_distances) {
      CHECK_CUDA(cudaFree(d_distances));
    }
    if (d_found_cnt) {
      CHECK_CUDA(cudaFree(d_found_cnt));
    }
    if (request) {
      CHECK_CUDA(cudaFreeHost(request));
    }
    if (buffer) {
      CHECK_CUDA(cudaHostUnregister(buffer));
      loader->destroy_buffer(buffer);
    }
    if (stream) {
      CHECK_CUDA(cudaStreamDestroy(stream));
    }
  }
}
