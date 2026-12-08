"""SOURCE ONLY query-free7B kernel arithmetic/selection test, not corpus residency.

Direct BUILD/LUT/FULL/TILE calls on frozen65536 training codes and9 training
residual probes. Never constructs ResidentProducer or changes its invariants.
Freeze: authorized_kernel_test, source_sha256, input_sha256, environment.
Root authorization + exclusive GPU reservation required before any execution.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse, fcntl, hashlib, json, signal, socket, subprocess, time
from pathlib import Path
import numpy as np
R = Path('/home/kexin/ivf-shared-layout-2026-11-18'); P = R / 'resident7/codec_pilot_v1'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''): h.update(b)
    return h.hexdigest()


def ah(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--freeze', type=Path, required=True); args = ap.parse_args()
    assert socket.gethostname() == 'kexin-server'
    F, fh = load(args.freeze), sha(args.freeze)
    assert F['authorized_kernel_test'] is True
    assert F['limits'] == dict(wall_seconds=600, host_rss_bytes=4 * 1024 ** 3, cupy_pool_bytes=128 * 1024 ** 2, cpu_threads=1, gpu_devices=1)
    signal.alarm(600)
    needed = {'test_native_7b_kernels.py', 'adaptive_native_producer_7b.py', 'adaptive_native_producer.py',
              'bounded_select.py', 'tiled_select.py', 'radix_select.py'}
    assert needed <= set(F['source_sha256'])
    for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    old = (R / 'adaptive_native_producer.py').read_bytes()
    needle = b'assert bits in (4,6,8);'
    assert old.count(needle) == 1
    assert (R / 'adaptive_native_producer_7b.py').read_bytes() == old.replace(needle, b'assert bits in (4,6,7,8);')
    sample = R / 'resident6/hierarchical/train_parents.npz'
    required = [P / 'complete.json', P / 'centroids_canonical.npy', P / 'sample_codes.u8.npy', sample]
    assert set(map(str, required)) <= set(F['input_sha256'])
    for p, h in F['input_sha256'].items(): assert sha(p) == h
    c = load(P / 'complete.json'); assert c['complete'] and c['code_bytes_per_vector'] == 7
    assert sha(required[1]) == c['canonical_file_sha256'] and sha(required[2]) == c['sample_codes_file_sha256']
    book = np.load(required[1]); codes = np.load(required[2]); x = np.load(sample)['residual']
    assert book.shape == (8, 128, 16) and book.dtype == np.float32 and ah(book) == c['canonical_content_sha256']
    assert codes.shape == (65536, 7) and codes.dtype == np.uint8
    assert x.shape == (65536, 128) and x.dtype == np.float32 and ah(x) == c['sample_residual_content_sha256']
    # Independent bit-position oracle rather than the GPU byte/shift algorithm.
    labels = (np.unpackbits(codes, axis=1, bitorder='little').reshape(-1, 8, 7).astype('u2') * (1 << np.arange(7))).sum(2)
    probes = np.vstack([np.zeros((1, 128), 'f4'), x[:8]])
    lock = (R / 'native_validation.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).decode().strip()
    out = R / 'resident7/native_kernel_parity_v1'; assert not out.exists(); out.mkdir()
    # No full-corpus abstraction instantiated: miniature kernel ABI fixture only.
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=128 * 1024 ** 2)
    from adaptive_native_producer_7b import BUILD, LUT, FULL, TILE
    from bounded_select import BoundedWorkspace
    props = cp.cuda.runtime.getDeviceProperties(0)
    env = dict(cupy=cp.__version__, cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()), cuda_driver=int(cp.cuda.runtime.driverGetVersion()),
               device_name=props['name'].decode(), device_total_bytes=int(props['totalGlobalMem']))
    assert env == F['environment']
    N = len(codes); counts = np.full(317, 128, dtype='u4'); counts[0] = 0; counts[1] = 257; counts[-1] = N - int(counts[:-1].sum())
    ends = np.r_[0, np.cumsum(counts)]; meta = np.empty((317, 2), 'u4'); meta[:, 0] = counts
    files = []
    for d in (0, 1):
        starts = np.r_[0, np.cumsum(counts[d::2])]; meta[d::2, 1] = starts[:-1]
        files.append(cp.asarray(np.concatenate([codes[int(ends[i]):int(ends[i + 1])] for i in range(d, 317, 2)])))
    cells = cp.arange(317, dtype='u4'); g = cp.asarray(meta); m = cp.empty((317, 4), 'u4'); device_ends = cp.empty(317, 'i4'); prefix = cp.empty(317, 'i4')
    coarse = cp.zeros((2, 1024, 64), 'f4'); b = cp.asarray(book); table = cp.empty((317, 8, 128), 'f4'); scores = cp.empty(N, 'f4')
    BUILD((1,), (512,), (cells, g, m, device_ends, prefix))
    blocks = int(((counts + 255) // 256).sum()); rows = []; start = time.monotonic()
    for probe_id, probe in enumerate(probes):
        assert time.monotonic() - start < 600
        q = cp.asarray(probe)
        LUT(((317 * 8 * 128 + 255) // 256,), (256,), (cells, q, coarse, b, table, np.int32(128)))
        FULL((blocks,), (256,), (files[0], files[1], m, prefix, table, scores, np.int32(7), np.int32(128)))
        actual = cp.asnumpy(scores)
        # Independent CPU float32 sequence matches declared scalar16+8 sums,
        # without importing any pilot ADC helper or GPU unpack implementation.
        reference = np.zeros(N, 'f4')
        for sub in range(8):
            acc = np.zeros(N, 'f4')
            for dim in range(16):
                delta = np.float32(probe[sub * 16 + dim] - book[sub, labels[:, sub], dim])
                acc = np.float32(acc + np.float32(delta * delta))
            reference = np.float32(reference + acc)
        assert np.array_equal(actual.view('u4'), reference.view('u4')) and ah(actual) == c['adc_probe_sha256'][probe_id]
        for offset, count in ((0, 257), (131, 4096), (N - 73, 73)):
            target = cp.empty(count, 'f4'); off = cp.asarray([offset], dtype='i4')
            TILE(((count + 255) // 256,), (256,), (files[0], files[1], m, device_ends, table, target, off, np.int32(N), np.int32(count), np.int32(7), np.int32(128)))
            assert np.array_equal(cp.asnumpy(target).view('u4'), reference[offset:offset + count].view('u4'))
        for k in (20000, 30000, 50000):
            selector = BoundedWorkspace(N, k); got = np.sort(cp.asnumpy(selector(scores)))
            expected = np.sort(np.lexsort((np.arange(N), reference))[:k]); assert np.array_equal(got, expected)
            del selector
        rows.append(dict(training_probe=probe_id, bitwise_adc=True, tile_slices_exact=True, topR_20k_30k_50k_exact=True, score_sha256=ah(actual)))
        assert cp.get_default_memory_pool().total_bytes() <= 128 * 1024 ** 2
        rss = next(int(line.split()[1]) * 1024 for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
        assert rss <= 4 * 1024 ** 3
    # Explicit boundary-tie selection control, independent of natural code ties.
    tied = cp.ones(N, 'f4')
    for k in (20000, 30000, 50000):
        selector = BoundedWorkspace(N, k); assert np.array_equal(np.sort(cp.asnumpy(selector(tied))), np.arange(k)); del selector
    for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    for p, h in F['input_sha256'].items(): assert sha(p) == h
    assert sha(args.freeze) == fh
    with (out / 'complete.json').open('x') as f:
        json.dump(dict(complete=True, freeze_sha256=fh, source_sha256=F['source_sha256'], rows=rows, ties_exact=True,
                       cupy_pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),
                       scope='Direct small kernel ABI test on65536 training codes; no public/application queries, no1B residency or native route/quality/E2E result'), f, indent=2)


if __name__ == '__main__': main()
