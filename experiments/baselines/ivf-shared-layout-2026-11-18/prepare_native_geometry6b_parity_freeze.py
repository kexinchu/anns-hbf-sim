"""Metadata-only draft freeze builder. Requires completed physical audit certificate.
No NumPy/CuPy import, candidate generation, GPU context, or execution authorization.
Output authorized_parity=false; root must issue a separate authorized freeze.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path

R = Path('/home/kexin/ivf-shared-layout-2026-11-18'); O = R / 'resident6'
B = Path('/data/bigann1b-gate'); P = O / 'geometry_full1b_v1'; A = O / 'geometry_native1917_v1/adapter'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''): h.update(b)
    return h.hexdigest()


def load(p): return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--output', type=Path, required=True); args = ap.parse_args()
    assert socket.gethostname() == 'kexin-server' and not args.output.exists()
    selfhash = sha(__file__)
    certpath = O / 'geometry_full1b_audit_wrapper_v1/certificate.json'
    cert = load(certpath); c = load(P / 'complete.json'); audit = load(P / 'independent_audit_v1/summary.json')
    terminalpath = certpath.parent / 'terminal.json'; terminal = load(terminalpath)
    assert cert['complete'] and cert['returncode'] == 0 and cert['before_after_equal']
    assert terminal['complete'] and terminal['returncode'] == 0 and terminal['reason'] is None
    assert sha(terminalpath) == cert['wrapper_terminal_sha256']
    assert sha(P / 'complete.json') == cert['rewrite_complete_sha256'] and cert['output_sha256'] == c['output_sha256']
    assert sha(P / 'independent_audit_v1/summary.json') == cert['audit_summary_sha256']
    assert audit['complete'] and cert['auditor_source_sha256'] == audit['source_sha256'] and cert['audit_freeze_sha256'] == audit['audit_freeze_sha256']
    for name in ('raw_file0.bin', 'raw_file1.bin', 'codes6_file0.bin', 'codes6_file1.bin', 'inverse.u32'):
        p = P / name; s = p.stat()
        assert cert['output_stats'][str(p)] == dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns, inode=s.st_ino, device=s.st_dev)
    sources = ['native_geometry6b_parity.py', 'run_native_geometry6b_parity.py', 'ordinary_serving.py',
               'adaptive_native_producer.py', 'bounded_select.py', 'tiled_select.py', 'radix_select.py']
    source_hashes = {n: sha(R / n) for n in sources}
    assert source_hashes['native_geometry6b_parity.py'] == '020cc83b013d5c9696d3fa582a11ced7a1fce59450caa4503c607ed8b4c6da58'
    assert source_hashes['run_native_geometry6b_parity.py'] == '60c2677b9334df27c701571954472636c4240829d98c440fabf9d0d372e47fbb'
    priorpath = O / 'native_training1917_root_freeze_v1.json'; prior = load(priorpath)
    for n in sources[2:]: assert source_hashes[n] == prior['source_sha256'][n]
    env = prior['environment']
    assert env == dict(cupy='14.2.0', cuda_runtime=12090, cuda_driver=13020,
                       device_name='NVIDIA GeForce RTX 4060 Laptop GPU', device_total_bytes=8186822656)
    mpath = O / 'training1917_membership_v1/manifest.json'; m = load(mpath); qids = m['uniform64']
    assert len(qids) == len(set(qids)) == 64
    inputs = [P / 'complete.json', P / 'contract.json', P / 'index.npz', P / 'independent_audit_v1/summary.json',
              O / 'geometry_full1b_watchdog_v1/terminal.json', A / 'complete.json', A / 'queries.jsonl',
              A / 'independent_audit_v1/summary.json', mpath, O / 'pq8x6_centroids_canonical.npy',
              B / 'imi-layout.npz', B / 'imi-centers.npz', B / 'query.bin', certpath, terminalpath, priorpath]
    journal = {r['qid']: r for r in map(json.loads, (A / 'queries.jsonl').read_text().splitlines())}
    for qi in qids:
        p = A / 'queries' / ('q' + str(qi) + '.npz')
        assert journal[qi]['role'] == 'eval' and sha(p) == journal[qi]['output_npz_sha256']
        inputs.append(p)
    result = dict(authorized_parity=False, source_sha256=source_hashes, input_sha256={str(p): sha(p) for p in inputs},
                  environment=env, audit_certificate=str(certpath), query_ids=qids,
                  physical_code_paths=[str(P / ('codes6_file' + str(d) + '.bin')) for d in (0, 1)],
                  physical_raw_paths=[str(P / ('raw_file' + str(d) + '.bin')) for d in (0, 1)],
                  limits=dict(wall_seconds=3600, host_rss_bytes=12 * 1024 ** 3, output_bytes=256 * 1024 ** 2, cpu_threads=1, gpu_devices=1),
                  builder_sha256=selfhash, scope='Draft only. Actual physical6B fixed64 functional parity; no performance or E2E claim. Separate root authorization required.')
    assert sha(__file__) == selfhash
    with args.output.open('x') as f:
        json.dump(result, f, indent=2); f.flush(); os.fsync(f.fileno())
    print('DRAFT_ONLY', args.output, flush=True)


if __name__ == '__main__': main()
