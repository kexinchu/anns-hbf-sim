"""Link against the frozen, locally built IVF-RaBitQ baseline objects."""
import argparse
from pathlib import Path
import shlex
import subprocess


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one source match for {old.splitlines()[0]}")
    return source.replace(old, new)


def packed_long_dot(source):
    source = '#include "rabitq_long_dot.cuh"\n' + source
    source = replace_once(source, "        // Hybrid granularity for IP2:", """        __shared__ LongDotScratch long_dot;
        const bool use_packed6 = params.ex_bits == 6 && params.D == 512;
        if (use_packed6) long_dot.load(shared_query, tid, num_threads);

        // Hybrid granularity for IP2:""")
    source = replace_once(source, """            float ip2 = 0.0f;
            for (uint32_t d = lane_id; d < params.D; d += raft::WarpSize) {
              ip2 += shared_query[d] * (float)extract_code(vec_long_code, d, params.ex_bits);
            }""", """            float ip2 = 0.0f;
            if (use_packed6) {
              ip2 = long_dot.dot(vec_long_code, shared_query, 0, LongDotScratch::groups, lane_id);
            } else {
              for (uint32_t d = lane_id; d < params.D; d += raft::WarpSize) {
                ip2 += shared_query[d] * (float)extract_code(vec_long_code, d, params.ex_bits);
              }
            }""")
    return replace_once(source, """            float partial = 0.0f;
            for (int d = dim_start + lane_id; d < dim_end; d += raft::WarpSize) {
              uint32_t code_val = extract_code(vec_long_code, d, params.ex_bits);
              partial += shared_query[d] * (float)code_val;
            }""", """            float partial = 0.0f;
            if (use_packed6) {
              const int units = (LongDotScratch::groups + warps_per_cand - 1) / warps_per_cand;
              const int first = my_subwarp * units;
              const int end = min(LongDotScratch::groups, first + units);
              partial = long_dot.dot(vec_long_code, shared_query, first, end, lane_id);
            } else {
              for (int d = dim_start + lane_id; d < dim_end; d += raft::WarpSize) {
                uint32_t code_val = extract_code(vec_long_code, d, params.ex_bits);
                partial += shared_query[d] * (float)code_val;
              }
            }""")


def trace_stages(source):
    source = """#include <cstdlib>
#include <fstream>
#include <vector>

__device__ __forceinline__ unsigned long long ann_stage_tick()
{
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
""" + source
    source = replace_once(source, "  // Phase 1: Bitwise inner product filter",
                          """  auto* trace = tid == 0 && params.fb_records
                   ? params.fb_records + size_t(blockIdx.x) * 7 : nullptr;
  if (trace) { trace[0] = ann_stage_tick(); trace[5] = range_len; }

  // Phase 1: Bitwise inner product filter""")
    source = replace_once(source, "  if (candidate_count == 0 && params.pairs_query_major)", """  if (trace) { trace[1] = ann_stage_tick(); trace[6] = candidate_count; }
  if (candidate_count == 0 && params.pairs_query_major)""")
    source = replace_once(source, "      // Phase 3 (WithEx): Warp-level IP2 computation + block-sort queue",
                          """      if (trace) trace[2] = ann_stage_tick();
      // Phase 3 (WithEx): Warp-level IP2 computation + block-sort queue""")
    source = replace_once(source, "        for (int round = 0; round < candidates_per_thread; round++)",
                          """        if (trace) trace[3] = ann_stage_tick();
        for (int round = 0; round < candidates_per_thread; round++)""")
    output = """        queue.store(params.d_topk_dists + output_offset,
                    (uint32_t*)(params.d_topk_pids + output_offset));
      }
    } else {
      // Phase 2+3 (NoEx)"""
    source = replace_once(source, output, output.replace("\n      }", "\n        if (trace) trace[4] = ann_stage_tick();\n      }"))
    # Write one invocation per file. A later invocation with the same path replaces it.
    launch = "  if (!use_4bit) {\n    if (cur_ivf.get_ex_bits() != 0)"
    source = replace_once(source, launch, """  const char* trace_path = std::getenv("ANN_IVF_STAGE_TRACE");
  size_t trace_words = trace_path ? size_t(gridDim) * 7 : 0;
  auto stage_trace = raft::make_device_vector<unsigned long long, int64_t>(handle_, trace_words);
  if (trace_words) {
    kernelParams.fb_records = stage_trace.data_handle();
    RAFT_CUDA_TRY(cudaMemsetAsync(kernelParams.fb_records, 0, trace_words * sizeof(unsigned long long), stream_));
  }

""" + launch)
    return replace_once(source, "  // Merge results", """  if (trace_words) {
    std::vector<unsigned long long> host(trace_words);
    RAFT_CUDA_TRY(cudaMemcpyAsync(host.data(), kernelParams.fb_records,
                                 host.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_));
    raft::resource::sync_stream(handle_);
    std::ofstream file(trace_path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(unsigned long long));
    RAFT_EXPECTS(file.good(), "could not write RaBitQ block stage timings");
  }

  // Merge results""")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path, help="local gpu-rabitq-feedback checkout and objects")
    p.add_argument("cuvs_build", type=Path, help="local GPU-CPU-ANNS build_ivf_rabitq")
    p.add_argument("out", type=Path)
    p.add_argument("--block-sort-256", action="store_true",
                   help="enable the native query-quantization block selection path at Top-256")
    p.add_argument("--cache-device-properties", action="store_true",
                   help="cache CUDA device properties on the search thread")
    p.add_argument("--long-dot", choices=("native", "packed-fp32", "bf16x2", "int8-dp4a"),
                   default="native", help="experimental six-bit long-code inner product")
    p.add_argument("--trace-stages", action="store_true",
                   help="enable per-block timings when ANN_IVF_STAGE_TRACE is set")
    a = p.parse_args()
    if a.cache_device_properties and not a.block_sort_256:
        p.error("--cache-device-properties requires --block-sort-256")
    if (a.trace_stages or a.long_dot != "native") and not a.block_sort_256:
        p.error("long-dot variants and stage tracing require --block-sort-256")
    a.out.mkdir(parents=True, exist_ok=True)
    build_dir = a.baseline.resolve() / "obj"
    flags = shlex.split((build_dir / "ivf_rabitq.cmd").read_text())
    first_define = next(i for i, flag in enumerate(flags) if flag.startswith("-D"))
    here = Path(__file__).resolve().parent
    obj = a.out / "native.o"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fPIC",
                    *flags[first_define:flags.index("-c")],
                    "-c", str(here / "native.cpp"), "-o", str(obj)], check=True)
    link = shlex.split((a.cuvs_build / "CMakeFiles/ivf_rabitq_10m.dir/link.txt").read_text())
    libs = link[link.index("-o") + 2:]
    cublas = next(Path(token) for token in libs if token.endswith("/libcublas.so.12"))
    original_query = a.baseline.resolve() / "query_original.o"
    if a.block_sort_256:
        baseline = a.baseline.resolve()
        out = a.out.resolve()
        source_dir = baseline / "upstream/cpp/src/neighbors/ivf_rabitq/gpu_index"
        header = (source_dir / "searcher_gpu.cuh").read_text()
        old_limit = "kMaxTopKBlockSort = 64"
        if header.count(old_limit) != 1:
            raise ValueError("expected the frozen RaBitQ block sort limit of 64")
        (out / "searcher_gpu_256.cuh").write_text(header.replace(
            old_limit, "kMaxTopKBlockSort = 256"))
        common = (source_dir / "searcher_gpu_common.cuh").read_text()
        (out / "searcher_gpu_common_256.cuh").write_text(common.replace(
            '#include "searcher_gpu.cuh"', '#include "searcher_gpu_256.cuh"'))
        query = (baseline / "query_original.cu").read_text()
        query = query.replace('#include "searcher_gpu.cuh"', '#include "searcher_gpu_256.cuh"')
        query = query.replace('#include "searcher_gpu_common.cuh"',
                              '#include "searcher_gpu_common_256.cuh"')
        representative = """    // Use a representative kernel for the maxThreadsPerBlock attribute. The
    // four BitwiseBlockSort variants (NumBits ∈ {4,8} × WithEx ∈ {0,1}) all
    // share the same launch bounds, so any of them gives a valid cap.
    cudaFuncAttributes kattrs{};
    RAFT_CUDA_TRY(cudaFuncGetAttributes(
      &kattrs,
      reinterpret_cast<const void*>(&computeInnerProductsWithBitwiseBlockSort<4, true, false>)));"""
        selected = """    // The resource-limited block size can differ across template variants.
    const bool with_ex = cur_ivf.get_ex_bits() != 0;
    auto kernel = with_ex ? computeInnerProductsWithBitwise<true>
                          : computeInnerProductsWithBitwise<false>;
    if (use_block_sort) {
      if (!use_4bit) {
        kernel = with_ex ? computeInnerProductsWithBitwiseBlockSort<8, true, false>
                         : computeInnerProductsWithBitwiseBlockSort<8, false, false>;
      } else if (use_query_byte_lut) {
        kernel = with_ex ? computeInnerProductsWithBitwiseBlockSort<4, true, true>
                         : computeInnerProductsWithBitwiseBlockSort<4, false, true>;
      } else {
        kernel = with_ex ? computeInnerProductsWithBitwiseBlockSort<4, true, false>
                         : computeInnerProductsWithBitwiseBlockSort<4, false, false>;
      }
    }
    cudaFuncAttributes kattrs{};
    RAFT_CUDA_TRY(cudaFuncGetAttributes(&kattrs, reinterpret_cast<const void*>(kernel)));"""
        if query.count(representative) != 1:
            raise ValueError("expected one representative kernel attribute lookup")
        query = query.replace(representative, selected)
        if a.cache_device_properties:
            lookup = """  cudaDeviceProp dev_props{};
  int dev_id = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev_id));
  RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props, dev_id));"""
            cached = """  int dev_id = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev_id));
  static thread_local int cached_dev_id = -1;
  static thread_local cudaDeviceProp dev_props{};
  if (dev_id != cached_dev_id) {
    RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props, dev_id));
    cached_dev_id = dev_id;
  }"""
            if query.count(lookup) != 1:
                raise ValueError("expected one CUDA device property lookup in the frozen kernel")
            query = query.replace(lookup, cached)
        variant_flags = []
        if a.long_dot != "native":
            query = packed_long_dot(query)
            variant_flags.append("-I" + str(here))
            if a.long_dot == "bf16x2":
                variant_flags.append("-DANN_LONG_DOT_BF16")
            elif a.long_dot == "int8-dp4a":
                variant_flags.append("-DANN_LONG_DOT_INT8")
        if a.trace_stages:
            query = trace_stages(query)
        source = out / "query_256.cu"
        source.write_text(query)
        original_query = out / "query_256.o"
        nvcc = shlex.split((build_dir / "searcher_gpu_quantize_query.cmd").read_text())
        subprocess.run([*nvcc[:nvcc.index("-c")], "-I" + str(source_dir), *variant_flags,
                        "-c", str(source), "-o", str(original_query)], check=True)
    exclude = {"main.o", "searcher_gpu_quantize_query.o"}
    baseline_objects = [str(file) for file in sorted(build_dir.glob("*.o"))
                        if file.name not in exclude]
    subprocess.run(["g++", "-shared", "-fopenmp", *baseline_objects, str(original_query),
                    str(obj), "-o", str(a.out / "native.so"), *libs,
                    str(cublas.with_name("libcublasLt.so.12"))], check=True)


if __name__ == "__main__":
    main()
