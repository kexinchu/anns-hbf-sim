"""Compile the pinned BANG-Base source and insert optional expanded-parent logging."""
import os
from pathlib import Path
import subprocess

root = Path("build/tier-frontier/graph").resolve()
src = root / "upstream/BANG_Base"
here = Path(__file__).resolve().parent
pin = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
assert pin == "c0ac04c4596a4a189c96173b881596ad00193cbe"
code = (src / "bang_search.cu").read_text()


def patch(marker, replacement):
    global code
    assert code.count(marker) == 1, marker
    code = code.replace(marker, replacement)


patch("m_objHostInst.numCPUthreads = 64;", "m_objHostInst.numCPUthreads = 4;")
marker = "bool nextIter = false;"
patch(marker, marker + """
    const char* trace = getenv("BANG_PARENT_FILE");
    std::vector<unsigned> parent_trace;
    if (trace) {
        parent_trace.assign(size_t(MAX_PARENTS_PERQUERY + 2) * numQueries, 0xffffffffu);
        for (int q = 0; q < numQueries; ++q) parent_trace[q] = m_objInputData.MEDOID;
    }
""")
marker = "unsigned curreParent = m_objHostInst.parents[ii*(SIZEPARENTLIST)+jj];;"
patch(marker, marker + """
                    if (trace) parent_trace.at(size_t(iter)*numQueries + ii) = curreParent;
""")
marker = "// Re-rnking end"
patch(marker, marker + """
    if (trace) {
        std::ofstream f(trace, std::ios::binary | std::ios::app);
        f.write((char*)&iter, sizeof(iter));
        f.write((char*)parent_trace.data(), size_t(iter)*numQueries*sizeof(unsigned));
        if (!f) abort();
    }
""")
patch('#include <omp.h>', '#include <omp.h>\n#include "adapter.cuh"')
marker = "m_objHostInst.numCPUthreads = 4;"
patch(marker, marker + "\n    graph_page::init(numQueries);")
marker = "// ToDo: Fetching the neighbours of Medoid and transferring them to GPU can be moved to Load Phase"
patch(marker, """
    if (graph_page::image) {
        graph_page::begin(0, true);
        for (int i=0; i<numQueries; ++i) graph_page::fetch(i, m_objInputData.MEDOID);
        graph_page::deliver<true>(numQueries, m_objGPUInst.d_neighbors_temp,
            m_objGPUInst.d_numNeighbors_query_temp, d_FPSetCoordsList, 0, m_objInputData.MEDOID);
        return;
    }
""" + marker)
marker = "cudaStreamSynchronize(m_objGPUInst.streamParent);"
patch(marker, marker+"\n        if (graph_page::image) graph_page::begin(m_objGPUInst.streamKernels, false);")
marker = "unsigned numParents = m_objHostInst.parents[ii*(SIZEPARENTLIST)];"
patch(marker, marker + "\n                if (graph_page::image) graph_page::staging[ii].slot = -1;")
marker = "unsigned offset_neighbors = ii * offset;"
patch(marker, """
                    if (graph_page::image) { graph_page::fetch(ii, curreParent); continue; }
""" + marker)
marker = "gpuErrchk(cudaMemcpyAsync(m_objGPUInst.d_neighbors_temp, m_objHostInst.neighbors,"
patch(marker, """
        if (graph_page::image) {
            graph_page::deliver<false>(numQueries, m_objGPUInst.d_neighbors_temp,
                m_objGPUInst.d_numNeighbors_query_temp, d_FPSetCoordsList + (iter*m_objHostInst.FPSetCoords_rowsize),
                m_objGPUInst.streamChildren);
        } else {
""" + marker)
marker = "#ifdef _NO_ASYNC_FP"
patch(marker, "}" + "\n" + marker)
cu = root / "bang.cu"
cu.write_text(code)
cccl = root / "deps/nvidia/cuda_cccl/include"
toolkit = Path("build/delta30/kernel/toolchain").resolve()
crt = Path(os.environ["CUDA_PATH"])
cupti = crt.parent / "cuda_cupti"
nvcc = toolkit / "bin/nvcc"
subprocess.run([nvcc, "-c", "-O3", "-arch=sm_89", "-std=c++17", "-Xcompiler", "-fopenmp",
                "-I"+str(here), "-I"+str(crt / "include"), "-I"+str(cccl), "-I"+str(src), cu, "-o", root/"bang.o"], check=True)
subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "-I"+str(crt/"include"), "-I"+str(toolkit/"include"),
                "-I"+str(cupti/"include"), "-I"+str(src), here/"driver.cpp", root/"bang.o",
                crt/"lib/libcudart.so.12", cupti/"lib/libcupti.so.12",
                "-Wl,-rpath,"+str(crt/"lib"), "-Wl,-rpath,"+str(cupti/"lib"), "-o", root/"bang"], check=True)
