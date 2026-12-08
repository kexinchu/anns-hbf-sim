"""SOURCE ONLY physical6B OrdinaryServing parity; no timing or serving claim.

Freeze: authorized_parity, source_sha256 (all imported local modules),
input_sha256 (metadata/reference files), environment (same native6B schema),
audit_certificate (post-audit immutable-output certificate path),
physical_code_paths/physical_raw_paths, query_ids (exact frozen uniform64).
Required metadata paths fixed below. Output fresh resident6/native_geometry6b_parity_v1.
Run only after physical rewrite terminal + independent32 audit PASS, under
run_native_geometry6b_parity.py. This worker does not implement GPU descriptors
or raw consumer; positions()/score D2H and CPU raw assembly are diagnostic.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import fcntl
import hashlib
import json
import socket
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

R = Path('/home/kexin/ivf-shared-layout-2026-11-18')
O = R / 'resident6'; B = Path('/data/bigann1b-gate')
P = O / 'geometry_full1b_v1'; A = O / 'geometry_native1917_v1/adapter'
OUT = O / 'native_geometry6b_parity_v1'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def stats(paths):
    result = {}
    for p in paths:
        s = p.stat()
        result[str(p)] = dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns,
                              ctime_ns=s.st_ctime_ns, inode=s.st_ino, device=s.st_dev)
    return result


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('x') as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--freeze', type=Path, required=True)
    args = ap.parse_args()
    need(socket.gethostname() == 'kexin-server', 'remote kexin only')
    F, fh = read(args.freeze), sha(args.freeze)
    need(F['authorized_parity'] is True, 'root parity authorization required')
    need(Path(F['audit_certificate']) == O / 'geometry_full1b_audit_wrapper_v1/certificate.json', 'fixed audit certificate path')
    required_sources = {'native_geometry6b_parity.py', 'run_native_geometry6b_parity.py',
                        'ordinary_serving.py', 'adaptive_native_producer.py', 'bounded_select.py',
                        'tiled_select.py', 'radix_select.py'}
    need(required_sources <= set(F['source_sha256']), 'source dependency binding')
    for n, h in F['source_sha256'].items():
        need(sha(R / n) == h, 'source hash')
    required_inputs = [P / 'complete.json', P / 'contract.json', P / 'index.npz',
                       P / 'independent_audit_v1/summary.json', O / 'geometry_full1b_watchdog_v1/terminal.json',
                       A / 'complete.json', A / 'queries.jsonl', A / 'independent_audit_v1/summary.json',
                       O / 'training1917_membership_v1/manifest.json', O / 'pq8x6_centroids_canonical.npy',
                       B / 'imi-layout.npz', B / 'imi-centers.npz', B / 'query.bin', Path(F['audit_certificate'])]
    need(set(map(str, required_inputs)) <= set(F['input_sha256']), 'required metadata inputs')
    for p, h in F['input_sha256'].items():
        need(sha(p) == h, 'input hash')
    c = read(P / 'complete.json'); audit = read(P / 'independent_audit_v1/summary.json')
    terminal = read(O / 'geometry_full1b_watchdog_v1/terminal.json')
    need(c['complete'] and terminal['complete'] and terminal['returncode'] == 0
         and terminal['bindings']['complete_sha256'] == sha(P / 'complete.json'), 'physical terminal')
    need(audit['complete'] and audit['rewrite_complete_sha256'] == sha(P / 'complete.json'), 'physical audit binding')
    for k in ('global_output_hashes_verified', 'all_cell_inverse_bijections_offsets', 'all_cached_inverse_matches', 'all_padding_zero'):
        need(audit[k] is True, 'physical audit gate')
    cert = read(F['audit_certificate'])
    need(cert['output_sha256'] == c['output_sha256'], 'certificate output hash binding')
    need(cert['complete'] is True and cert['before_after_equal'] is True and cert['returncode'] == 0
         and cert['audit_summary_sha256'] == sha(P / 'independent_audit_v1/summary.json')
         and cert['rewrite_complete_sha256'] == sha(P / 'complete.json')
         and cert['auditor_source_sha256'] == audit['source_sha256']
         and cert['audit_freeze_sha256'] == audit['audit_freeze_sha256'], 'post-audit immutable output certificate')
    need(len(audit['sample_replays']) == 32 and all(r['geometry_exact'] and r['raw_code_copermutation_exact'] for r in audit['sample_replays']), 'physical sample parity')
    bc = read(A / 'complete.json'); ba = read(A / 'independent_audit_v1/summary.json')
    need(bc['complete'] and ba['complete'] and ba['adapter_complete_sha256'] == sha(A / 'complete.json')
         and ba['all_stored_native_score_digest_matches'] and ba['all64_prior_quality_service_parity'], 'B audit gate')
    need(sha(A / 'queries.jsonl') == bc['outputs']['queries.jsonl'] and sha(P / 'index.npz') == c['index_sha256'], 'metadata chain')
    m = read(O / 'training1917_membership_v1/manifest.json')
    qids = F['query_ids']; need(qids == m['uniform64'] and len(set(qids)) == 64, 'fixed64 order')
    rows = {r['qid']: r for r in map(json.loads, (A / 'queries.jsonl').read_text().splitlines())}
    for qi in qids:
        need(rows[qi]['role'] == 'eval' and rows[qi]['rawquality_executed'], 'B fixed64 reference')
        need(sha(A / 'queries' / ('q' + str(qi) + '.npz')) == rows[qi]['output_npz_sha256'], 'B candidate reference')
    codes = [P / ('codes6_file' + str(d) + '.bin') for d in (0, 1)]
    rawpaths = [P / ('raw_file' + str(d) + '.bin') for d in (0, 1)]
    need(F['physical_code_paths'] == list(map(str, codes)) and F['physical_raw_paths'] == list(map(str, rawpaths)), 'explicit NEW physical paths; no fallback')
    layout = np.load(B / 'imi-layout.npz'); counts, offsets = layout['counts'], layout['offsets']
    index = np.load(P / 'index.npz'); inverse_starts = index['inverse_record_offsets']
    need(np.array_equal(index['counts'], counts) and np.array_equal(index['raw_page_offsets'], offsets), 'physical offset parity')
    starts = [np.r_[0, np.cumsum(counts[d::2])] for d in (0, 1)]
    centers = np.load(B / 'imi-centers.npz')['centers']
    books = np.load(O / 'pq8x6_centroids_canonical.npy').reshape(8, 64, 16)
    need(ah(books) == 'bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83', 'same6B book')
    observed = codes + rawpaths + [P / 'inverse.u32', B / 'query.bin']
    provenance = stats(observed)
    for path in codes + rawpaths + [P / 'inverse.u32']:
        need(provenance[str(path)] == cert['output_stats'][str(path)], 'physical file changed after audit')
    # No GPU import/context before correctness gates, exclusive lock and idle check.
    lock = (R / 'native_validation.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    need(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).decode().strip(), 'GPU already owned')
    need(not OUT.exists(), 'fresh output'); OUT.mkdir()
    atomic(OUT / 'launch.json', dict(freeze_sha256=fh, input_sha256=F['input_sha256'], source_sha256=F['source_sha256'], provenance=provenance, query_ids=qids,
        limits=dict(wall_seconds=3600, host_rss_bytes=12 * 1024 ** 3, output_bytes=256 * 1024 ** 2),
        scope='Functional actual physical6B only; CPU D2H/assembly validation is not a serving endpoint or timing result'))
    import cupy as cp
    from adaptive_native_producer import ResidentProducer
    from ordinary_serving import OrdinaryServing
    props = cp.cuda.runtime.getDeviceProperties(0)
    env = dict(cupy=cp.__version__, cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),
               cuda_driver=int(cp.cuda.runtime.driverGetVersion()), device_name=props['name'].decode(), device_total_bytes=int(props['totalGlobalMem']))
    need(env == F['environment'], 'native environment drift')
    p = ResidentProducer(6, codes, books, counts, starts, centers, max_r=50000, reserve_bytes=8388608,
                         expected_file_sha={x.name: c['output_sha256'][x.name] for x in codes})
    s = OrdinaryServing(p, 50000, 'custom', 0)
    need(s.full_capacity >= p.max_n, 'full-score parity requires full path; no fallback')
    atomic(OUT / 'memory.json', dict(environment=env, arena=s.memory(), ledger=p.ledger,
        note='Historical144R staging only for this diagnostic; future descriptor+sector consumer204R and other arrays must be reserved before arena separately'))
    result = []; page_read_bytes = 0; inverse_read_bytes = 0
    dtype = np.dtype([('id', '<u4'), ('v', 'u1', 128)])
    try:
        with (B / 'query.bin').open('rb') as queryfile, (P / 'inverse.u32').open('rb') as invfile:
            need(struct.unpack('<II', queryfile.read(8)) == (10000, 128), 'query schema')
            for qi in qids:
                need(stats(observed) == provenance, 'physical input changed')
                with np.load(A / 'queries' / ('q' + str(qi) + '.npz')) as z:
                    cells, ends = z['cells'].copy(), z['ends'].copy()
                    expected = z['coorder_new_positions'].astype('i4')
                need(np.array_equal(np.diff(ends), counts[cells]), 'same route/cell cardinalities')
                queryfile.seek(8 + qi * 128); qb = np.frombuffer(queryfile.read(128), dtype='u1').copy(); need(len(qb) == 128, 'query short read')
                s.run(cells, qb.astype('f4')); p.stream.synchronize()
                need(s.last_kind == 'full', 'no tiled parity fallback')
                got = s.positions()  # explicitly diagnostic CPU transfer/sort, never a free endpoint
                need(np.array_equal(got, expected), 'actual coordered GPU candidate positions differ from B')
                scores = cp.asnumpy(s.w.candidates[:p.n], stream=p.stream)
                oldorder_hash = hashlib.sha256()
                for j, cell in enumerate(cells):
                    cell = int(cell); n = int(counts[cell])
                    invfile.seek(int(inverse_starts[cell]) * 4); inv = np.fromfile(invfile, dtype='<i4', count=n)
                    need(len(inv) == n and np.all(inv >= 0) and np.all(inv < n), 'inverse slice')
                    inverse_read_bytes += n * 4
                    oldorder_hash.update(np.ascontiguousarray(scores[int(ends[j]):int(ends[j + 1])][inv]).tobytes())
                need(oldorder_hash.hexdigest() == rows[qi]['actual_full_gpu_score_sha256'], 'FULL GPU score permutation differs from old native score SHA')
                del scores, inv
                j = np.searchsorted(ends, got, side='right') - 1
                addresses = (cells[j] % 2).astype('u8') * (1 << 50) + offsets[cells[j]].astype('u8') * 4096 + (got - ends[j]).astype('u8') * 132
                payload = np.empty((50000, 132), dtype='u1'); cache = {}; page_masks = {}
                handles = [path.open('rb') for path in rawpaths]
                try:
                    for i, a in enumerate(map(int, addresses)):
                        f, local = a >> 50, a & ((1 << 50) - 1); remaining = 132; dst = 0
                        while remaining:
                            page, off = divmod(local, 4096); key = (f, page)
                            if key not in cache:
                                handles[f].seek(page * 4096); block = handles[f].read(4096)
                                need(len(block) == 4096, 'physical raw page short read'); cache[key] = block; page_read_bytes += 4096
                            take = min(remaining, 4096 - off)
                            page_key = (f << 38) + page
                            bits = ((1 << ((off + take + 63) // 64)) - 1) ^ ((1 << (off // 64)) - 1)
                            page_masks[page_key] = page_masks.get(page_key, 0) | bits
                            payload[i, dst:dst + take] = np.frombuffer(cache[key], dtype='u1', count=take, offset=off)
                            local += take; dst += take; remaining -= take
                finally:
                    for handle in handles: handle.close()
                need(len(cache) == rows[qi]['actual_coorder']['pages'], 'physical page count equals B')
                need(ah(np.asarray(list(page_masks), dtype='<u8')) == rows[qi]['ordered_page_sha256']
                     and ah(np.asarray(list(page_masks.values()), dtype='<u8')) == rows[qi]['ordered_mask_sha256'], 'physical ordered page/mask parity')
                records = payload.reshape(-1).view(dtype); ids = records['id']
                delta = records['v'].astype('i4') - qb.astype('i4'); distances = (delta * delta).sum(axis=1, dtype='i8')
                top = np.lexsort((ids, distances))[:10]; ref = rows[qi]['coorder_quality']
                need(ah(ids[top]) == ref['top10_ids_sha256'] and ah(distances[top]) == ref['top10_distances_sha256'], 'physical original-ID/intL2 top10 differs from B')
                row = dict(qid=qi, n=int(p.n), actual_positions_sha256=ah(got), fullscore_old_order_sha256=oldorder_hash.hexdigest(),
                           actual_gpu_candidates_exact=True, fullscore_permutation_exact=True, physical_raw_top10_exact=True,
                           top10_ids_sha256=ah(ids[top]), top10_distances_sha256=ah(distances[top]), pages=len(cache))
                result.append(row); atomic(OUT / 'progress.json', dict(complete=False, rows=result))
                del payload, cache, page_masks, records, ids, delta, distances, got
        need(stats(observed) == provenance and sha(args.freeze) == fh, 'terminal provenance')
        for n, h in F['source_sha256'].items(): need(sha(R / n) == h, 'terminal source')
        for path, h in F['input_sha256'].items(): need(sha(path) == h, 'terminal input')
        atomic(OUT / 'complete.json', dict(complete=True, freeze_sha256=fh, rows=result, memory_ledger=p.ledger,
            diagnostic_raw_page_read_bytes=page_read_bytes, diagnostic_inverse_read_bytes=inverse_read_bytes,
            scope='Actual physical6B code corpus GPU candidates/fullscore parity +CPU exact newraw ID/intL2 top10. No latency, GPU descriptor/consumer, transport or E2E measurement.'))
    finally:
        s.close()


if __name__ == '__main__':
    main()
