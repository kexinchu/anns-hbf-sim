// Public cuVS API bridge; no private ABI reinterpretation or kernel implementation.
#include <cuvs/selection/select_k.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <cstdint>
#include <exception>
#include <string>
static thread_local std::string last_error;
extern "C" const char* selector_air_error() { return last_error.c_str(); }
extern "C" void* selector_air_create(void* stream) {
  try {
    auto* res = new raft::resources;
    raft::resource::set_cuda_stream(*res, rmm::cuda_stream_view{static_cast<cudaStream_t>(stream)});
    raft::resource::set_workspace_to_global_resource(*res, std::size_t{512*1024*1024});
    return res;
  } catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
extern "C" int selector_air_destroy(void* handle) {
  try { delete static_cast<raft::resources*>(handle); return 0; }
  catch (const std::exception& e) { last_error=e.what(); return -1; }
}
extern "C" int selector_air_run(void* handle, const float* input, int64_t n,
                                float* values, int64_t* indices, int64_t k, int algorithm) {
  try {
    if (algorithm < 0 || algorithm > 3 || k <= 0 || k > n) return -2;
    auto in=raft::make_device_matrix_view<const float,int64_t>(input,1,n);
    auto val=raft::make_device_matrix_view<float,int64_t>(values,1,k);
    auto idx=raft::make_device_matrix_view<int64_t,int64_t>(indices,1,k);
    cuvs::selection::select_k(*static_cast<raft::resources*>(handle), in, std::nullopt,
                             val,idx,true,false,static_cast<cuvs::selection::SelectAlgo>(algorithm));
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
