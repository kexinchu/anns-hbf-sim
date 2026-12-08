#include <iostream>
#include <fstream>
#include <cassert>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <string>
#include <map>
#include <memory>
#include <vector>

#include <sys/time.h>

//#include "ssd_io.hpp"
#include "hybrid.hpp"
#include "bc_gate.hpp"

#include "common.hpp"
#include "common_cuda.cuh"

#include "nav_graph.hpp"
//#include "ssd_search_kernel.hpp"
#include "hyd_task_runner.cuh"
#include "ssd_search.hpp"

#include "io/interface.hpp"

#define REPORT(fmt, ...) printf("[REPORT] " fmt "\n", __VA_ARGS__)

namespace gustann {
  namespace { int32_t* cache_map_device=nullptr;uint8_t* cache_data_device=nullptr;uint32_t* split_adjacency=nullptr;int split_stride=65; }
  #include "nav_cache.inc"
  int bc_split_stride(){return split_stride;}
  const uint32_t* bc_split_adjacency(){return split_adjacency;}
  int32_t* bc_cache_mapping_device(){return cache_map_device;}
  uint8_t* bc_cache_pages_device(){return cache_data_device;}


  namespace {
    class HostRegisterGuard {
    public:
      HostRegisterGuard(void* ptr, size_t bytes) : ptr_(ptr) {
        CHECK_CUDA(cudaHostRegister(ptr_, bytes, cudaHostRegisterDefault));
      }

      ~HostRegisterGuard() {
        if (ptr_) {
          cudaHostUnregister(ptr_);
        }
      }

      HostRegisterGuard(const HostRegisterGuard&) = delete;
      HostRegisterGuard& operator=(const HostRegisterGuard&) = delete;

    private:
      void* ptr_;
    };
  } // namespace

  HybridExecutor::HybridExecutor(const Layout &layout,
                                 const DataType &data_type,
                                 const std::string &fpath,
                                 const HybridExecutorConfig &config)
    : layout_(layout), data_type_(data_type) {
    mini_batch_ = config.mini_batch;
    thread_cnt_ = config.thread_cnt;
    ctx_per_thread_ = config.ctx_per_thread;
    
    FILE *input = fopen(fpath.c_str(), "rb");
    if (!input) {
      ERROR("Failed to open index file: {}", fpath);
      exit(-1);
    }
    

    starter_ = new uint8_t[PAGE_SIZE];
    fseek(input, (long) PAGE_SIZE * (layout_.enter_point / layout_.nodes_per_page + 1), SEEK_SET);
    fread((char *)starter_, sizeof(char), PAGE_SIZE, input);
    

    if(const char*overlay=getenv("BC_EDGE_OVERLAY")){std::ifstream f(overlay,std::ios::binary);f.seekg(uint64_t(layout_.enter_point)*65*4);f.read((char*)starter_+2048,65*4);if(!f)throw std::runtime_error("starter overlay read");}
    fclose(input);


    if (config.use_backend == HybridExecutorConfig::SPDK) {
#ifdef USE_SPDK
      const auto& ssds = config.ssd_lists;
      if (ssds.empty()) {
        ERROR("NO SSD IN USE!");
        exit(-1);
      }
      loader_ = create_spdk_loader(ssds, mini_batch_ * ctx_per_thread_,
                                   thread_cnt_, thread_cnt_ * ctx_per_thread_);
#else
      ERROR("SPDK Not Supported! Please recompile with `cmake "
            "-DGUSTANN_USE_SPDK=ON`");
      exit(-1);
#endif
    } else if (config.use_backend == HybridExecutorConfig::MEMORY) {
      loader_ = create_mem_loader_sync(fpath.c_str(), layout_.num_pages);
      if(getenv("BC_SPLIT_ADJ")){
        split_stride=getenv("BC_SEARCH_DEGREE")?atoi(getenv("BC_SEARCH_DEGREE"))+1:65;
        if(split_stride!=33&&split_stride!=65)throw std::runtime_error("unsupported resident degree");
        CHECK_CUDA(cudaMalloc(&split_adjacency,layout_.num_pages*split_stride*4));
        const uint64_t chunk_nodes=8192;std::vector<uint32_t> rows(chunk_nodes*split_stride);
        FILE*f=fopen(fpath.c_str(),"rb");FILE*ov=getenv("BC_EDGE_OVERLAY")?fopen(getenv("BC_EDGE_OVERLAY"),"rb"):nullptr;
        for(uint64_t begin=0;begin<layout_.num_pages;begin+=chunk_nodes){uint64_t n=std::min(chunk_nodes,layout_.num_pages-begin);
          for(uint64_t j=0;j<n;j++){FILE*src=ov?ov:f;uint64_t off=ov?(begin+j)*65*4:(begin+j+1)*PAGE_SIZE+2048;fseeko(src,off,SEEK_SET);if(fread(rows.data()+j*split_stride,4,split_stride,src)!=split_stride)throw std::runtime_error("resident adjacency read");if(rows[j*split_stride]>=split_stride)throw std::runtime_error("degree exceeds resident stride");}
          CHECK_CUDA(cudaMemcpy(split_adjacency+begin*split_stride,rows.data(),n*split_stride*4,cudaMemcpyHostToDevice));
        }fclose(f);if(ov)fclose(ov);
      }
      bc_init_adjacency_cache(fpath,layout_.num_pages,layout_.nodes_per_page,layout_.data_size);
      {size_t f,t;CHECK_CUDA(cudaMemGetInfo(&f,&t));uint64_t ctx=getenv("BC_CONTEXT_BYTES")?std::stoull(getenv("BC_CONTEXT_BYTES")):0;bc_gate_memory(t-f,t-f-ctx,0);}
      uint64_t nc=bc_cache_count();
      if(nc){
        const int32_t* mapping=bc_cache_mapping_host();
        CHECK_CUDA(cudaMalloc(&cache_map_device,layout_.num_pages*4));
        CHECK_CUDA(cudaMemcpy(cache_map_device,mapping,layout_.num_pages*4,cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&cache_data_device,nc*PAGE_SIZE));
        std::vector<uint32_t> ids(nc);for(uint64_t id=0;id<layout_.num_pages;id++)if(mapping[id]>=0)ids[mapping[id]]=id;
        FILE*f=fopen(bc_raw_packed()?getenv("BC_RAW_FBIN"):fpath.c_str(),"rb");FILE*ov=!bc_raw_packed()&&getenv("BC_EDGE_OVERLAY")?fopen(getenv("BC_EDGE_OVERLAY"),"rb"):nullptr;
        const uint64_t chunk_pages=4096;uint8_t*chunk;CHECK_CUDA(cudaMallocHost(&chunk,chunk_pages*PAGE_SIZE));
        size_t cf,ct;CHECK_CUDA(cudaMemGetInfo(&cf,&ct));uint64_t context=getenv("BC_CONTEXT_BYTES")?std::stoull(getenv("BC_CONTEXT_BYTES")):0;bc_gate_memory(ct-cf,ct-cf-context,chunk_pages*PAGE_SIZE);
        for(uint64_t start=0;start<nc;start+=chunk_pages){uint64_t take=std::min(chunk_pages,nc-start);
          for(uint64_t j=0;j<take;j++){uint32_t id=ids[start+j];fseeko(f,bc_raw_packed()?8+uint64_t(id/2)*PAGE_SIZE:uint64_t(id+1)*PAGE_SIZE,SEEK_SET);if(fread(chunk+j*PAGE_SIZE,1,PAGE_SIZE,f)!=PAGE_SIZE)throw std::runtime_error("cache page read");if(ov){fseeko(ov,uint64_t(id)*65*4,SEEK_SET);if(fread(chunk+j*PAGE_SIZE+2048,4,65,ov)!=65)throw std::runtime_error("cache overlay read");}}
          CHECK_CUDA(cudaMemcpy(cache_data_device+start*PAGE_SIZE,chunk,take*PAGE_SIZE,cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaFreeHost(chunk));fclose(f);if(ov)fclose(ov);
      }
    } else if (config.use_backend == HybridExecutorConfig::URING) {
#ifdef USE_URING
      loader_ = create_uring_loader(fpath.c_str(), thread_cnt_ * ctx_per_thread_);
#else
      ERROR("io_uring Not Supported! Please recompile with `cmake "
            "-DGUSTANN_USE_URING=ON`");
      exit(-1);
#endif
    } else if (config.use_backend == HybridExecutorConfig::AIO) {
#ifdef USE_AIO
      loader_ = create_aio_loader(fpath.c_str(), thread_cnt_ * ctx_per_thread_);
#else
      ERROR("AIO Not Supported! Please recompile with `cmake "
            "-DGUSTANN_USE_AIO=ON`");
      exit(-1);
#endif
    } else {
      ERROR("Wrong IO Backend setting!");
      exit(-1);
    }

  }

  HybridExecutor::~HybridExecutor() {
    bc_free_adjacency_cache();
    if(split_adjacency)cudaFree(split_adjacency);split_adjacency=nullptr;
    if(cache_map_device)cudaFree(cache_map_device);if(cache_data_device)cudaFree(cache_data_device);
    cache_map_device=nullptr;cache_data_device=nullptr;
    delete[] starter_;
  }

  void HybridExecutor::search(const float *qdata, int num_queries, int topk,
                             int ef_search, int *nns, float *distances, int *found_cnt,
                              PQSearch *pq_, NavGraph *nav_,
                              GustANNStats *stats
                             ) {
    int batch_cnt = mini_batch_ * thread_cnt_ * ctx_per_thread_;
    //num_queries = 1;
    HostRegisterGuard qdata_guard((void*)qdata,
                                  sizeof(float) * num_queries * layout_.num_dims);

    if (pq_) {
      pq_->init_device(layout_.num_dims, layout_.num_data, batch_cnt,
                       ef_search);
    } else {
      ERROR("PQ is not inited!");
      throw;
    }
    
    std::atomic<int> tot_reads(0);

    std::vector<int> start_pts(num_queries, -1);

    std::atomic<int> cur(0);
    //cur = 56521;
    auto worker = [&](int threadid) {
      bind_core(threadid * 2 + 21);

      bool finished = false;
      int tot_task = 0;
      std::vector<std::unique_ptr<TaskRunner>> tasks;
      tasks.reserve(ctx_per_thread_);
      for (int i = 0; i < ctx_per_thread_; i++) {
        tasks.emplace_back(std::make_unique<TaskRunner>(
            threadid, threadid * ctx_per_thread_ + i,
            mini_batch_, (int)layout_.num_dims, topk,
            layout_.num_data, getenv("BC_SEARCH_DEGREE")?atoi(getenv("BC_SEARCH_DEGREE")):(int)layout_.max_m0, ef_search,
            (int)layout_.enter_point, starter_, pq_,
            (int)layout_.nodes_per_page, (int)layout_.node_size,
            (int)layout_.data_size, data_type_, loader_, nav_));
      }
      size_t bc_free,bc_total; CHECK_CUDA(cudaMemGetInfo(&bc_free,&bc_total));
      uint64_t bc_context = getenv("BC_CONTEXT_BYTES") ? std::stoull(getenv("BC_CONTEXT_BYTES")) : 0;
      uint64_t bc_refine_width=std::max(1,16384/mini_batch_);if(getenv("BC_RERANK_R"))bc_refine_width=std::min(bc_refine_width,uint64_t(std::stoull(getenv("BC_RERANK_R"))));
      bc_gate_memory(bc_total-bc_free,bc_total-bc_free-bc_context,
                     uint64_t(num_queries)*layout_.num_dims*4 + uint64_t(batch_cnt)*4 + (bc_deferred_refine() ? uint64_t(thread_cnt_)*ctx_per_thread_*mini_batch_*bc_refine_width*4096:0));
      double t0 = elapsed();
      INFO("Thread {} started", threadid);

      while(!finished) {
        finished = true;
        for (auto& task: tasks) {
          if (task->update_state()) {
            if (cur.load() < num_queries) {
              int qstart = cur.fetch_add(mini_batch_);             
              int qend = std::min(qstart + mini_batch_, num_queries);
              int qcnt = qend - qstart;
              //printf("!!! %d %d\n", qstart, qcnt);
              if (qstart < num_queries) {
#ifdef CACHE_START
                for (int i = qstart; i < qend; i++) {
                  if (start_pts[i % 10000] != -1) {
                    start_pts[i] = start_pts[i % 10000];
                  }
                }
#endif
                task->init_query(qdata + (int64_t) qstart * layout_.num_dims, qcnt,
                                 nns + qstart * topk,
                                 distances + qstart * topk,
                                 found_cnt + qstart,
                                 start_pts.data() + qstart, qstart);
                finished = false;
              }
              tot_task += qcnt;
            }
          } else {
            finished = false;
          }
        }
      }

      double tot_gpu = 0;
      double tot_ssd = 0;

      double tot_init_issue = 0;
      double tot_gpu_issue = 0;
      double tot_ssd_issue = 0;
      double tot_fin_issue = 0;

      double tot_lat = 0;
      int cnt_batch = 0;
#ifdef LOAD_PROBE
      std::vector<std::vector<double>> round_probe;
      std::map<std::pair<int, int>, int> tot_freq;
#endif
      for (auto& task: tasks) {
        tot_reads.fetch_add(task->num_reads);
        tot_gpu += task->time_gpu;
        tot_ssd += task->time_ssd;

        tot_init_issue += task->time_init_issue;
        tot_gpu_issue += task->time_gpu_issue;
        tot_ssd_issue += task->time_ssd_issue;
        tot_fin_issue += task->time_fin_issue;
        tot_lat += task->latency;
        cnt_batch += task->cnt_query;
#ifdef LOAD_PROBE
        for (int i = 0; i < (int) task->ssd_overall.size(); i++) {
          if (i == (int) round_probe.size()) {
            round_probe.push_back(std::vector<double>(task->sample_ssd));
          }
          for (int j = 0; j < task->sample_ssd; j++) {
            round_probe[i][j] += task->ssd_overall[i][j];
            //printf("%lf\n", task->ssd_overall[i][j]);
          }
        }
        for (auto x: task->freq) {
          tot_freq[x.first] += x.second;
        }
#endif
      }
      double t1 = elapsed();
      INFO("Thread {}: {} / {} s, {} queries in {} s, {} qps",
           threadid, tot_gpu, tot_ssd, tot_task, t1 - t0, tot_task / (t1 - t0));
      INFO("Thread {}: Init {}, GPU {}, SSD {}, FIN {}",
           threadid, tot_init_issue, tot_gpu_issue, tot_ssd_issue, tot_fin_issue);
      INFO("Thread {}: Latency {} ms",
           threadid, tot_lat / cnt_batch * 1000);
      REPORT("LAT%d %lf", threadid, tot_lat / cnt_batch * 1000);
#ifdef LOAD_PROBE
#if 1
      int tot_r = round_probe.size();
      for (int i = 0; i < tot_r; i++) {
        printf("%lf ", round_probe[i].front() / cnt_batch);
      }
      printf("\n");
      for (int i = 0; i < tot_r; i++) {
        printf("%lf ", round_probe[i].back() / cnt_batch);
      }
      printf("\n");
#endif
#if 1
      std::map<int, std::vector<int>> g;
      for (auto x: tot_freq) {
        g[x.first.first].push_back(x.second);
      }
      int y = 0;
      for (auto &x: g) {
        auto &v = x.second;
        std::sort(v.begin(), v.end());
        std::reverse(v.begin(), v.end());
        printf("%d\t%d\t%lu\n", v[0], v[(v.size() - 1) / 2], v.size());
        if (y++ < 3) {
          const int G = 50;
          for (int i = 0; i < G; i++) {
            printf("%d ", v[i * v.size() / G]);
          }
          
          printf("%d \n", v.back());
          const int X = 500;
          const int Y = 50;
          for (int i = 0; i <= Y; i++) {
            printf("%d ", v[i * v.size() / X]);
          }
          printf("%d\n", v.back());
        }        

      }
#endif
#endif
    };

    std::vector<std::thread> th;
    CHECK_CUDA(cudaDeviceSynchronize());
    double start = elapsed();
    for (int i = 0; i < thread_cnt_; i++) {
      th.emplace_back(worker, i);
    }

    for (int i = 0; i < thread_cnt_; i++) {
      th[i].join();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double end = elapsed();
    DEBUG("End Search");
    INFO("Use time: {}", end - start);
    if (stats) {
      stats->run_time = end - start;
    }
    INFO("Total reads: {}", tot_reads.load());
    REPORT("Time %lf", end - start);
    REPORT("IO %d", tot_reads.load());
    CHECK_CUDA(cudaDeviceSynchronize());

  }
}
