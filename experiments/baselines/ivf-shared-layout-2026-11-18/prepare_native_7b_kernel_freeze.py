"""Metadata-only7B kernel-test draft; authorized_kernel_test stays false."""
import argparse, hashlib, json, os, socket
from pathlib import Path
R = Path('/home/kexin/ivf-shared-layout-2026-11-18'); P = R / 'resident7/codec_pilot_v1'
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path, required=True); args = ap.parse_args()
    assert socket.gethostname() == 'kexin-server' and not args.output.exists()
    names = ['test_native_7b_kernels.py', 'run_native_7b_kernels.py', 'prepare_native_7b_kernel_freeze.py',
             'adaptive_native_producer_7b.py', 'adaptive_native_producer.py', 'bounded_select.py', 'tiled_select.py', 'radix_select.py']
    sources = {n: sha(R / n) for n in names}
    old = (R / 'adaptive_native_producer.py').read_bytes(); needle = b'assert bits in (4,6,8);'
    assert old.count(needle) == 1
    assert (R / 'adaptive_native_producer_7b.py').read_bytes() == old.replace(needle, b'assert bits in (4,6,7,8);')
    priorpath = R / 'resident6/native_training1917_root_freeze_v1.json'; prior = load(priorpath)
    for n in names[4:]: assert sources[n] == prior['source_sha256'][n]
    env = prior['environment']
    assert env == dict(cupy='14.2.0', cuda_runtime=12090, cuda_driver=13020, device_name='NVIDIA GeForce RTX 4060 Laptop GPU', device_total_bytes=8186822656)
    paths = [P / 'complete.json', P / 'centroids_canonical.npy', P / 'sample_codes.u8.npy',
             R / 'resident6/hierarchical/train_parents.npz', priorpath]
    inputs = {str(p): sha(p) for p in paths}
    c = load(paths[0]); assert c['complete'] and c['samples'] == 65536 and c['code_bytes_per_vector'] == 7
    assert inputs[str(paths[1])] == c['canonical_file_sha256'] and inputs[str(paths[2])] == c['sample_codes_file_sha256']
    assert inputs[str(paths[3])] == c['input_sha256'][str(paths[3])]
    result = dict(authorized_kernel_test=False, source_sha256=sources, input_sha256=inputs, environment=env,
                  limits=dict(wall_seconds=600, host_rss_bytes=4 * 1024 ** 3, cupy_pool_bytes=128 * 1024 ** 2, cpu_threads=1, gpu_devices=1),
                  source_delta=dict(base_sha256=sources['adaptive_native_producer.py'], patched_sha256=sources['adaptive_native_producer_7b.py'],
                                    exact_only_replacement='assert bits in (4,6,8); -> assert bits in (4,6,7,8);'),
                  scope='Draft only. Query-free kernel arithmetic/selection on fixed training pilot, not1B residency. Pool excludes CUDA context. Root authorization and external watchdog required.')
    for n, h in sources.items(): assert sha(R / n) == h
    with args.output.open('x') as f: json.dump(result, f, indent=2); f.flush(); os.fsync(f.fileno())
    print('DRAFT_ONLY', args.output, flush=True)
if __name__ == '__main__': main()
