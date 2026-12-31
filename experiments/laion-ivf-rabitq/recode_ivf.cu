#include <cuvs/neighbors/ivf_rabitq.hpp>
#include "ivf_gpu.cuh"

#include <cuda_runtime_api.h>
#include <fstream>
#include <stdexcept>
#include <string>

namespace ivf = cuvs::neighbors::ivf_rabitq;
namespace {
thread_local std::string error;
}

extern "C" const char* ivf_recode_error() { return error.c_str(); }

extern "C" int ivf_recode(const float* base, const float* centers, const unsigned* assignments,
                          int bits, const char* frozen_layout, const char* output)
{
    try {
        constexpr int rows = 1'000'000, dim = 512, lists = 1024;
        constexpr int rotation_offset = 41 + lists * 8;
        std::ifstream reference(frozen_layout, std::ios::binary);
        reference.seekg(rotation_offset);
        if (!reference) throw std::runtime_error("cannot read frozen rotation");
        raft::resources resources;
        ivf::index<int64_t> index(resources, rows, dim, lists, bits);
        auto& inner = index.rabitq_index();
        inner.rotator().load(reference);
        if (!reference) throw std::runtime_error("invalid frozen rotation");
        inner.construct_on_gpu(base, centers, assignments, true);
        ivf::serialize(resources, output, index);
        return 0;
    } catch (const std::exception& ex) {
        error = ex.what();
        return 1;
    }
}
