"""Remote CPU-only author-method pivot preparation; never imports CUDA."""
import socket
assert socket.gethostname().split('.')[0] == 'cloudsys02', 'Remote experiments only'
import hashlib, json, os, resource, shutil, struct, subprocess, time
from collections import deque
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
AUTHOR = Path('/home/kec23008/hbf-diskann-2026-11-23/gustann')
BUILDER_ROOT = Path('/home/kec23008/bc-native-closedloop-20261123/aisaq')
BUILDER = BUILDER_ROOT / 'build/apps/build_memory_index'
BASE = Path('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
FROZEN = Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b/revisions/formal-affinity-v4/src')
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

commands = []
def command(args, log):
    args = [str(x) for x in args]
    commands.append(args)
    with (P / log).open('w') as f:
        subprocess.run(['nice', '-n', '10', *args], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)

def audit(out, expected):
    mapping = np.loadtxt(out/'map.txt', dtype=np.uint32)
    assert mapping.shape == (expected,) and np.all(mapping[1:] > mapping[:-1])
    with BASE.open('rb') as f: n,d = struct.unpack('<II', f.read(8))
    assert (n,d) == (10004480,512) and int(mapping[-1]) < n
    arrays = []
    for fn in ['data.bin', 'nav_index.data']:
        with (out/fn).open('rb') as f: shape = struct.unpack('<II', f.read(8))
        assert shape == (expected,d)
        assert (out/fn).stat().st_size == 8+expected*d*4
        arrays.append(np.memmap(out/fn, mode='r', dtype='<f4', offset=8, shape=shape))
    original = np.memmap(BASE, mode='r', dtype='<f4', offset=8, shape=(n,d))
    for lo in range(0,expected,4096):
        hi=min(expected,lo+4096)
        assert np.array_equal(arrays[0][lo:hi], arrays[1][lo:hi])
        assert np.array_equal(arrays[0][lo:hi], original[mapping[lo:hi]])
    with (out/'nav_index').open('rb') as f:
        size,degree,start,frozen=struct.unpack('<QIIQ',f.read(24))
        assert size == (out/'nav_index').stat().st_size
        assert 28 <= degree <= 32 and frozen == 0 and start < expected
        graph=np.full((expected,degree),-1,dtype=np.int32);degrees=[]
        for i in range(expected):
            count=struct.unpack('<I',f.read(4))[0]
            assert 0<count<=degree
            nei=np.frombuffer(f.read(4*count),dtype='<u4')
            assert len(nei)==count and np.all(nei<expected)
            assert len(np.unique(nei))==count
            graph[i,:count]=nei;degrees.append(count)
        assert not f.read(1)
    # Check both serialized graph reachability and the actual author's first-28-edge view.
    reach={}
    for edge_limit in [degree,28]:
        seen=np.zeros(expected,dtype=bool);seen[start]=True;queue=deque([int(start)])
        while queue:
            u=queue.popleft()
            for v in graph[u,:edge_limit]:
                if v<0: break
                if not seen[v]:seen[v]=True;queue.append(int(v))
        reach[str(edge_limit)]=int(seen.sum())
    np.array([expected,1],dtype='<u4').tofile(out/'nav_index.tags')
    with (out/'nav_index.tags').open('ab') as f: mapping.astype('<i4').tofile(f)
    gpu_vectors=expected*d*4;gpu_graph=expected*degree*4
    return dict(samples=expected,dim=d,metric='raw_squared_l2',max_degree=degree,start=start,
        frozen_points=frozen,mean_degree=float(np.mean(degrees)),reachable_from_start=reach,
        gpu_static_bytes=gpu_vectors+gpu_graph,gpu_vectors_bytes=gpu_vectors,
        gpu_graph_bytes=gpu_graph,host_retained_payload_bytes=gpu_vectors+gpu_graph+expected*4,
        query_additional_global_allocations='none in inspected entry kernel; reuses existing request/neighbor buffers',
        entry_kernel_semantics=dict(retained_candidates=4,examined_edges_per_node=28,output_entries=1,
            passed_init_ef_is_unused=True,query_dim512_uses_global_memory=True,
            entry_only=True,continuous_navigation=False),
        files={fn:dict(bytes=(out/fn).stat().st_size,sha256=sha(out/fn)) for fn in
            ['data.bin','map.txt','nav_index','nav_index.data','nav_index.tags']})

P.mkdir(parents=True,exist_ok=True)
source_files=[AUTHOR/'scripts/gen_pivot_graph.sh',AUTHOR/'bin/gen_small_file.cpp',
    BUILDER_ROOT/'source/apps/build_memory_index.cpp',BUILDER_ROOT/'source/src/in_mem_graph_store.cpp',
    FROZEN/'nav_graph.cu',FROZEN/'nav_graph.hpp',FROZEN/'impl/nav.cuh',FROZEN/'hyd_task_runner.cu']
evidence=P/'source_evidence';evidence.mkdir(exist_ok=True)
for i,f in enumerate(source_files):shutil.copyfile(f,evidence/f'{i}_{f.name}')
command(['/usr/bin/g++','-O3','-std=c++17',AUTHOR/'bin/gen_small_file.cpp','-o',P/'gen_small_file'],'compile_sampler.log')
command([BUILDER,'--help'],'builder_help.txt')
manifest=dict(host=socket.gethostname(),kind='CPU preparation only; no GPU queries or timings',
    base=str(BASE),base_bytes=BASE.stat().st_size,base_mtime_ns=BASE.stat().st_mtime_ns,
    builder=str(BUILDER),builder_sha256=sha(BUILDER),
    builder_source_revision=(BUILDER_ROOT/'source-revision.txt').read_text().strip(),
    builder_note='AiSAQ checkout standard DiskANN MEMORY Vamana path, full precision, no disk/PQ build',
    sampler='unmodified GustANN gen_small_file.cpp, std::mt19937(114514), shuffle without replacement, then sort ids',
    sampler_sha256=sha(P/'gen_small_file'),
    source_hashes={str(f):sha(f) for f in source_files},env={k:env[k] for k in
        ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},
    split=dict(training=[0,4096],calibration=[4096,4608],test=[4608,8704]),
    query_use='none: pivot construction uses only base vectors',outputs=[])
for count in [10000,100000]:
    out=P/f'pivot_{count}';out.mkdir(exist_ok=True)
    if (out/'nav_index').exists():raise RuntimeError(f'Refusing to overwrite {out}')
    t=time.perf_counter()
    command([P/'gen_small_file',count,4,BASE,out/'data.bin',out/'map.txt'],f'sample_{count}.log')
    command([BUILDER,'--data_type','float','--dist_fn','l2','--index_path_prefix',out/'nav_index',
        '--data_path',out/'data.bin','-R','32','-L','50','-T','8','--alpha','1.2','--build_PQ_bytes','0'],f'build_{count}.log')
    metadata=audit(out,count);metadata['preparation_seconds']=time.perf_counter()-t
    metadata['status']='CPU construction and file audit passed; native GPU integration untested'
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2));manifest['outputs'].append(metadata)
    manifest['commands']=commands
    (P/'preparation_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('PIVOT_READY',count,metadata['gpu_static_bytes'],metadata['reachable_from_start'],flush=True)
manifest['children_peak_rss_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
manifest['complete']=True
(P/'preparation_manifest.json').write_text(json.dumps(manifest,indent=2))
print('CPU_PIVOT_PREPARATION_COMPLETE',flush=True)
