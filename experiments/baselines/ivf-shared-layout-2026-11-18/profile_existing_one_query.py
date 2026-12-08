"""Cloud02-only bounded real-input attribution; not the 4060/1B experiment.

Source preparation only until root approves an exact command/freeze.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='8', CUDA_VISIBLE_DEVICES='0')
import argparse, fcntl, hashlib, json, socket, subprocess, time
from pathlib import Path

R = Path('/home/kec23008/ivf-shared-layout-2026-11-18')
INDEX = R/'refine_inputs/ivf4096_pq40.faiss'
QUERIES = R/'refine_inputs/train_queries.npz'
EXPECTED = {
    str(INDEX): 'ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00',
    str(QUERIES): 'ea3324a819dbf3110b6a191a659cbe472a81717f0c2f1e25ef05206fa87a92b3',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(8*1024**2): h.update(b)
    return h.hexdigest()

def main():
    assert socket.gethostname().startswith('cloudsys02')
    a = argparse.ArgumentParser()
    a.add_argument('--freeze', required=True)
    a.add_argument('--mode', choices=['ordinary', 'profile'], required=True)
    a.add_argument('--output', required=True)
    a.add_argument('--reference')
    args = a.parse_args()
    freeze = Path(args.freeze); fh = sha(freeze)
    F = json.loads(freeze.read_text())
    assert F['authorized'] is True and F['source_sha256'] == sha(__file__)
    assert F['input_sha256'] == EXPECTED
    assert F['policy'] == dict(query_row=0, nprobe=256, width=1024, gpu=0,
                              omp_threads=8, scratch_bytes=536870912,
                              warmups=1, ordinary_repetitions=3, profile_repetitions=1)
    for p,h in EXPECTED.items(): assert sha(p) == h
    lock = (R/'single_query_counter.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Under ncu its target may already appear; allow only this process.
    pids = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                   '--format=csv,noheader']).decode().strip().splitlines()
    assert all(int(p.strip()) == os.getpid() for p in pids if p.strip())
    D = Path(args.output); assert not D.exists(); D.mkdir()
    import numpy as np
    import cupy as cp
    import faiss
    assert faiss.__version__ == '1.14.1'
    faiss.omp_set_num_threads(8)
    q = np.ascontiguousarray(np.load(QUERIES)['queries'][:1], dtype='f4')
    assert q.shape == (1,200) and np.isfinite(q).all()
    cpu = faiss.read_index(str(INDEX))
    assert cpu.ntotal == 10000000 and cpu.metric_type == faiss.METRIC_INNER_PRODUCT
    res = faiss.StandardGpuResources(); res.setTempMemory(512*1024**2)
    gpu = faiss.index_cpu_to_gpu(res,0,cpu); gpu.nprobe=256
    warm_d,warm_i = gpu.search(q,1024); cp.cuda.Device(0).synchronize()
    times=[]
    if args.mode == 'ordinary':
        assert args.reference is None
        for _ in range(3):
            start=time.perf_counter_ns()
            d,i=gpu.search(q,1024); cp.cuda.Device(0).synchronize()
            times.append((time.perf_counter_ns()-start)/1000)
            assert np.array_equal(i,warm_i) and np.array_equal(d.view('u4'),warm_d.view('u4'))
    else:
        assert args.reference
        refpath=Path(args.reference)
        assert sha(refpath)==F['ordinary_reference_sha256']
        ref=np.load(refpath)
        assert np.array_equal(q,ref['query'])
        cp.cuda.runtime.profilerStart()
        try:
            d,i=gpu.search(q,1024); cp.cuda.Device(0).synchronize()
        finally:
            cp.cuda.runtime.profilerStop()
        assert np.array_equal(i,ref['ids']) and np.array_equal(d.view('u4'),ref['scores'].view('u4'))
        assert np.array_equal(i,warm_i) and np.array_equal(d.view('u4'),warm_d.view('u4'))
    assert (i>=0).all() and (i<10000000).all() and np.isfinite(d).all()
    with (D/'actual.npz').open('wb') as f:
        np.savez(f,query=q,ids=i,scores=d); f.flush(); os.fsync(f.fileno())
    for p,h in EXPECTED.items(): assert sha(p)==h
    assert sha(freeze)==fh and sha(__file__)==F['source_sha256']
    result=dict(complete=True,freeze_sha256=fh,mode=args.mode,
                actual_sha256=sha(D/'actual.npz'),unprofiled_wall_us=times,
                faiss=faiss.__version__,cupy=cp.__version__,
                scope='One existing T2I training query on A6000. Profile-mode times intentionally absent; counter replay is not ordinary latency. No 4060/1B inference, recall or HBF execution.')
    with (D/'complete.json').open('x') as f:
        json.dump(result,f,indent=2); f.flush(); os.fsync(f.fileno())
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
