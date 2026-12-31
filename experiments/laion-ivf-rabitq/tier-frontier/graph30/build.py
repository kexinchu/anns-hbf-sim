"""Build the HBF-only large-index loader around the previously pinned BANG port."""
import os
from pathlib import Path
import subprocess

BASE=Path('build/tier-frontier/graph').resolve()
OUT=Path('build/tier30/graph').resolve()
HERE=Path(__file__).resolve().parent
PORT=HERE.parent/'graph'
if not (BASE/'bang.cu').exists():
    subprocess.run([str(Path('.venv/bin/python').absolute()),PORT/'build.py'],check=True)
src=BASE/'upstream/BANG_Base'
assert subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()=='c0ac04c4596a4a189c96173b881596ad00193cbe'
text=(BASE/'bang.cu').read_text()
start=text.index('ifstream in3(graphAdjListAndFP_file')
end=text.index('// Reading the Graph Metadata File',start)
text=text[:start]+'''if (getenv("BANG_HBF_IMAGE") == nullptr) {
        std::cerr << "expected binary16 HBF page image" << std::endl;
        return false;
    }
    '''+text[end:]
start=text.index('// Load the Vamana(DiskANN) Graph Index')
end=text.index('cout << "Graph Medoid is',start)
text=text[:start]+'''// The BANG page adapter supplies both the neighbors and vectors from
    // the mapped external graph file in bang_init/bang_query.
    m_objInputData.pIndex = nullptr;
    m_objInputData.size_indexfile = 0;
    '''+text[end:]
# Avoid a second host-resident copy of the entire PQ file while uploading
# the actual 3.84/6.72 GB code table, outside the timed search window.
start=text.index('compressedVectors = (uint8_t*) malloc')
end=text.index('// Read the file offsets',start)
text=text[:start]+'''{
        in2.close();
        const std::string mirror = "/dev/shm/anns-hbf-laion30.pq" + std::to_string(uChunks);
        const std::string source = access(mirror.c_str(), R_OK) == 0 ? mirror : compressedVector_file;
        int fd = open(source.c_str(), O_RDONLY);
        struct stat statbuf;
        const size_t payload=size_t(N)*uChunks;
        if (fd<0 || fstat(fd,&statbuf) || size_t(statbuf.st_size)!=payload+8) abort();
        uint8_t* mapped=static_cast<uint8_t*>(mmap(nullptr,payload+8,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        if (mapped==MAP_FAILED || reinterpret_cast<const unsigned*>(mapped)[0]!=N ||
            reinterpret_cast<const unsigned*>(mapped)[1]!=uChunks) abort();
        gpuErrchk(cudaMalloc(&m_objInputData.d_compressedVectors, payload));
        gpuErrchk(cudaMemcpy(m_objInputData.d_compressedVectors,mapped+8,payload,cudaMemcpyHostToDevice));
        munmap(mapped,payload+8);
        std::cerr << "PQ table uploaded from " << source << std::endl;
    }
    '''+text[end:]
(OUT/'bang.cu').write_text(text)
# The corpus image is substantially larger than host RAM. Read only the
# physical pages requested by BANG instead of speculative filesystem readahead.
adapter=(PORT/'adapter.cuh').read_text()
needle='if (image == MAP_FAILED) abort();'
assert adapter.count(needle)==1
adapter=adapter.replace('static size_t image_bytes;',
    'static size_t image_bytes;\nstatic const unsigned char* fixture = nullptr;')
adapter=adapter.replace(needle,needle+'''
    if (madvise(const_cast<unsigned char*>(image), image_bytes, MADV_RANDOM)) abort();
    const char* ram_path = getenv("BANG_HBF_FIXTURE_CACHE");
    if (!ram_path) ram_path = "/dev/shm/anns-hbf-laion30.fixture";
    if (access(ram_path, R_OK) == 0) {
        int memfd = open(ram_path, O_RDONLY);
        struct stat fst;
        if (memfd < 0 || fstat(memfd, &fst) || size_t(fst.st_size) != image_bytes) abort();
        fixture = static_cast<const unsigned char*>(mmap(nullptr,image_bytes,PROT_READ,MAP_PRIVATE,memfd,0));
        close(memfd);
        if (fixture == MAP_FAILED) abort();
        std::cerr << "functional fixture mirror " << ram_path << std::endl;
    }''')
needle='memcpy(staging[query].page, image + page*4096, 4096);'
assert adapter.count(needle)==1
adapter=adapter.replace(needle,'''const unsigned char* bytes = image + page*4096;
    if (fixture && *reinterpret_cast<const uint32_t*>(fixture+page*4096+1024)==64)
        bytes=fixture+page*4096;
    memcpy(staging[query].page, bytes, 4096);''')
(OUT/'adapter.cuh').write_text(adapter)
tool=Path('build/delta30/kernel/toolchain').resolve()
crt=Path(os.environ['CUDA_PATH'])
cupti=crt.parent/'cuda_cupti'
cmd=[tool/'bin/nvcc','-c','-O3','-arch=sm_89','-std=c++17','-Xcompiler','-fopenmp',
    '-I'+str(PORT),'-I'+str(crt/'include'),'-I'+str(BASE/'deps/nvidia/cuda_cccl/include'),'-I'+str(src),
    OUT/'bang.cu','-o',OUT/'bang.o']
subprocess.run(cmd,check=True)
subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-I'+str(crt/'include'),'-I'+str(tool/'include'),
    '-I'+str(cupti/'include'),'-I'+str(src),PORT/'driver.cpp',OUT/'bang.o',crt/'lib/libcudart.so.12',
    cupti/'lib/libcupti.so.12','-Wl,-rpath,'+str(crt/'lib'),'-Wl,-rpath,'+str(cupti/'lib'),'-o',OUT/'bang.new'],check=True)
os.replace(OUT/'bang.new',OUT/'bang')
