#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_runtime_api.h>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace ivf = cuvs::neighbors::ivf_rabitq;
namespace {
constexpr int64_t dimension = 512;
thread_local std::string error;

struct Search {
    rmm::mr::pool_memory_resource pool{rmm::mr::cuda_memory_resource{}, 128ull << 20, 2ull << 30};
    decltype(rmm::mr::set_current_device_resource(pool)) old_resource =
        rmm::mr::set_current_device_resource(pool);
    raft::resources handle;
    std::unique_ptr<ivf::index<int64_t>> index;

    Search() { raft::resource::set_cuda_stream_pool(handle, std::make_shared<rmm::cuda_stream_pool>(1)); }
    ~Search() {
        index.reset();
        rmm::mr::set_current_device_resource(std::move(old_resource));
    }
};

template<class F> int checked(F action) {
    try {
        action();
        return 0;
    } catch (const std::exception& ex) {
        error = ex.what();
        return -1;
    }
}
}

extern "C" const char* ivf_error() { return error.c_str(); }

extern "C" int ivf_build(const float* base, int64_t rows, int bits, const char* path) {
    return checked([&] {
        Search state;
        ivf::index_params p;
        p.n_lists = 1024;
        p.bits_per_dim = bits;
        auto view = raft::make_device_matrix_view<const float, int64_t>(base, rows, dimension);
        auto index = ivf::build(state.handle, p, view);
        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        ivf::serialize(state.handle, path, index);
    });
}

extern "C" int ivf_open(const char* path, cudaStream_t stream, Search** out) {
    return checked([&] {
        auto state = std::make_unique<Search>();
        raft::resource::set_cuda_stream(state->handle, rmm::cuda_stream_view{stream});
        state->index = std::make_unique<ivf::index<int64_t>>(state->handle);
        ivf::deserialize(state->handle, path, state->index.get());
        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        *out = state.release();
    });
}

extern "C" int ivf_search(Search* state, int probes, int64_t batch, int64_t count,
                          const float* query, int64_t* ids, float* scores) {
    return checked([&] {
        ivf::search_params params;
        params.n_probes = probes;
        ivf::search(state->handle, params, *state->index,
                    raft::make_device_matrix_view<const float, int64_t>(query, batch, dimension),
                    raft::make_device_matrix_view<int64_t, int64_t>(ids, batch, count),
                    raft::make_device_matrix_view<float, int64_t>(scores, batch, count));
    });
}

extern "C" void ivf_close(Search* state) { delete state; }
