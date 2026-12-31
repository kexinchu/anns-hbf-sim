"""E047/T171. Vary lane count in the reviewed BANG port, preserve all kernels."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

GRAPH = Path('build/tier30/graph')
PORT = Path('experiments/laion-ivf-rabitq/tier-frontier/graph')
CUPTI = Path('/home/kexin/.cache/uv/archive-v0/_vezMGQ422ZmqrnP/nvidia/cuda_cupti')
BATCHES = (4, 64, 128, 256, 512, 1024, 32, 16, 8, 2, 1)
DATA = Path('build/laion-ivf')

def sha(p):
    with p.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def replace_once(src, old, new):
    assert src.count(old)==1, old
    return src.replace(old,new)

def compile_native(raw):
    out = raw / 'src'
    out.mkdir()
    base = Path('build/tier-frontier/graph')
    src = base / 'upstream/BANG_Base'
    rev = subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()
    assert rev=='c0ac04c4596a4a189c96173b881596ad00193cbe'
    paths = [GRAPH/'adapter.cuh', GRAPH/'bang.cu', PORT/'driver.cpp', src/'bang.h']
    (raw / 'build.json').write_text(json.dumps(dict(rev=rev,source_sha256={str(p):sha(p) for p in paths}),indent=2))
    (out/'bang.cu').write_bytes((GRAPH/'bang.cu').read_bytes())
    adapter = (GRAPH/'adapter.cuh').read_text()
    for old,new in [
        ('std::vector<std::array<int64_t, 7>> cuts;', 'std::vector<int64_t> cuts;'),
        ('cuts.reserve(150000);', 'cuts.reserve(600000);'),
        ('cuts.push_back({ready, now(), -1, -1, -1, -1, -1});',
         'auto end=now(); const size_t a=cuts.size(); cuts.resize(a+3+capacity,-1); cuts[a]=ready; cuts[a+1]=end;'),
        ('capacity != 4 || query < 0 || query >= 4','query < 0 || query >= capacity'),
        ('cuts.back()[3 + query]','cuts[cuts.size()-capacity+query]'),
        ('cuts.back()[2]', 'cuts[cuts.size()-capacity-1]')
    ]:
        adapter = replace_once(adapter,old,new)
    (out/'adapter.cuh').write_text(adapter)
    driver=(PORT/'driver.cpp').read_text()
    for old,new in [
        ('int b = 4;', 'int b = atoi(getenv("BANG_BATCH")); if (b < 1) return 3;'),
        ('m->start, m->end, 9};','m->start, m->end, 9, 0};'),
        ('k->start, k->end, static_cast<uint64_t>(op)};',
         'k->start, k->end, static_cast<uint64_t>(op), uint64_t(k->gridX)*k->gridY*k->gridZ};'),
        ('ann.bang_free();','cudaMemGetInfo(&avail,&total); std::cout<<"device_final_bytes "<<(total-avail)<<std::endl; ann.bang_free();')
    ]:
        driver=replace_once(driver,old,new)
    (out/'driver.cpp').write_text(driver)
    tool=Path('build/delta30/kernel/toolchain').resolve()
    crt=Path(os.environ['CUDA_PATH'])
    subprocess.run([tool/'bin/nvcc','-c','-O3','-arch=sm_89','-std=c++17','-Xcompiler','-fopenmp',
        '-I'+str(PORT),'-I/home/kexin/.cache/uv/.tmpxv3Voh/triton/backends/nvidia/include','-I'+str(crt/'include'),'-I'+str(base/'deps/nvidia/cuda_cccl/include'),'-I'+str(src),
        out/'bang.cu','-o',out/'bang.o'],check=True)
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-I'+str(crt/'include'),'-I'+str(tool/'include'),
        '-I'+str(CUPTI/'include'),'-I'+str(src),out/'driver.cpp',out/'bang.o',crt/'lib/libcudart.so.12',
        CUPTI/'lib/libcupti.so.12','-Wl,-rpath,'+str(crt/'lib'),'-Wl,-rpath,'+str(CUPTI/'lib'),'-o',out/'bang'],check=True)

def calibrate(raw, build):
    sys.path.insert(0,'experiments/E046_motivation-sg3/code')
    from collect_bang import write_fixture, IMAGE
    exe = build/'src/bang'
    query = GRAPH/'test.queries'
    q=np.load(DATA/'graph-v1/query.npy',mmap_mode='r')[:1024]
    assert query.read_bytes()==np.asarray(q.shape,'<u4').tobytes()+q.tobytes()
    paths=[exe,query,GRAPH/'laion_disk_metadata.bin',GRAPH/'laion_pq_pivots.bin',
           Path('experiments/E046_motivation-sg3/code/collect_bang.py')]
    manifest=dict(source_sha256={str(p):sha(p) for p in paths}, grid=BATCHES, omp=2,
                  native_omp_fetch_threads=4, libraries=subprocess.check_output(['ldd',exe],text=True))
    for p in [IMAGE,GRAPH/'laion_pq_compressed.bin']:
        manifest[str(p)] = dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
    (raw/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='e047-bang-') as tmp:
        fixture = Path(tmp)/'graph.fixture'
        write_fixture(fixture)
        cases = raw/'native'
        cases.mkdir()
        for b in BATCHES:
            env=dict(os.environ,BANG_HBF_IMAGE=str(IMAGE),BANG_HBF_FIXTURE_CACHE=str(fixture),
                     BANG_BATCH=str(b),OMP_NUM_THREADS='2')
            for mode,n in [(2,1024),(1,max(128,b))]:
                stem = cases/f'b{b}.m{mode}'
                with Path(str(stem)+'.log').open('x') as log:
                    subprocess.run([exe,GRAPH/'laion',query,stem,'77',str(n),str(mode)],
                                   env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                assert Path(str(stem)+'.ids').stat().st_size==n*10*8
                print('native completed',b,mode,n,flush=True)

if __name__ == '__main__':
    if len(sys.argv)==2:
        compile_native(Path(sys.argv[1]))
    else:
        calibrate(Path(sys.argv[1]),Path(sys.argv[2]))
