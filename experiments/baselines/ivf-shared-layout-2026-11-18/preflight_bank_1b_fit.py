"""Read-only metadata preflight; NEVER fits a bank map or reads eval outcomes.

Run only after B complete, with four coordinator-frozen JSON SHA256 bindings.
Independent B audit may run concurrently; this output NEVER authorizes fitting.
Source-only until independent review/explicit execution authorization.
"""
import os
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_var] = '1'
import argparse
import hashlib
import json
import platform
import resource
import signal
import socket
import sys
import time
from pathlib import Path
import numpy as np

GIB = 1024 ** 3
TRAIN, EVAL = 1917, 64
CHUNK = 262144


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound_json(path, expected):
    require(len(expected) == 64 and sha(path) == expected, 'JSON SHA mismatch: ' + str(path))
    with Path(path).open() as f:
        return json.load(f)


def file_snapshot(path):
    s = Path(path).stat()
    return dict(device=s.st_dev, inode=s.st_ino, size=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def read_machine():
    info = {'hostname': socket.gethostname(), 'python': sys.version,
            'numpy': np.__version__, 'platform': platform.platform()}
    for path in ('/proc/meminfo', '/proc/self/cgroup',
                 '/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'):
        try:
            info[path] = Path(path).read_text()[:16384]
        except OSError as e:
            info[path] = 'unavailable: ' + str(e)
    info['rlimit_as'] = list(resource.getrlimit(resource.RLIMIT_AS))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--b-dir', type=Path, required=True)
    for name in ('complete', 'launch', 'membership', 'inventory'):
        if name not in ('complete', 'launch'):
            p.add_argument('--' + name, type=Path, required=True)
        p.add_argument('--' + name + '-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    require(socket.gethostname().startswith(('cloudsys01', 'kexin-server')),
            'remote cloudsys01/kexin-server only; no local execution')
    self_sha_at_entry = sha(__file__)
    require(not args.output.exists(), 'fresh output required')
    # Protective bounds for metadata only; these are not fit execution budgets.
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    cap = min(16 * GIB, hard) if hard != resource.RLIM_INFINITY else 16 * GIB
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('metadata wall cap 900s')))
    signal.alarm(900)
    start = time.monotonic()
    cpath, lpath = args.b_dir / 'complete.json', args.b_dir / 'launch_manifest.json'
    c = bound_json(cpath, args.complete_sha256)
    launch = bound_json(lpath, args.launch_sha256)
    membership = bound_json(args.membership, args.membership_sha256)
    inventory = bound_json(args.inventory, args.inventory_sha256)
    require(c.get('complete') is True and c['queries'] == TRAIN + EVAL
            and c['train_queries'] == TRAIN and c['eval_queries'] == EVAL, 'B completeness/shape')
    qids = membership['train_query_ids'] + membership['uniform64']
    require(len(membership['train_query_ids']) == TRAIN and len(membership['uniform64']) == EVAL
            and len(qids) == len(set(qids)) == TRAIN + EVAL, 'membership uniqueness/shape')
    require(launch['query_ids'] == qids and launch['roles'] == ['train'] * TRAIN + ['eval'] * EVAL,
            'launch query IDs/roles differ from frozen membership')
    lengths = inventory['file_pages']
    require(len(lengths) == 2 and all(type(n) is int and n >= 0 for n in lengths), 'file lengths')
    total = sum(lengths)
    require(0 < total < 2 ** 32 and inventory['total_slots'] == total
            and inventory['file_bytes'] == [4096 * n for n in lengths]
            and inventory['extent_audit']['complete'] is True, 'extent/domain inventory')
    files = {n: args.b_dir / n for n in ('query_offsets.u64', 'query_ids.u32', 'coorder_pages.u64')}
    input_snapshots = {name: file_snapshot(path) for name, path in files.items()}
    # Whole page-file SHA includes eval page bytes, solely for integrity; no eval
    # page statistics, masks, query outcomes, quality logs or per-query NPZ are read.
    verified = {}
    for name, path in files.items():
        verified[name] = sha(path)
        require(verified[name] == c['outputs'][name], 'B output SHA: ' + name)
    require(files['query_offsets.u64'].stat().st_size == (TRAIN + EVAL + 1) * 8
            and files['query_ids.u32'].stat().st_size == (TRAIN + EVAL) * 4, 'CSR metadata byte size')
    offsets = np.fromfile(files['query_offsets.u64'], dtype='<u8')
    ids = np.fromfile(files['query_ids.u32'], dtype='<u4')
    require(ids.tolist() == qids and int(offsets[0]) == 0
            and np.all(offsets[1:] >= offsets[:-1]), 'CSR IDs/offset ordering')
    all_i = int(offsets[-1])
    require(all_i == c['csr_page_incidents'] and files['coorder_pages.u64'].stat().st_size == 8 * all_i,
            'CSR payload byte size')
    incidences = int(offsets[TRAIN])
    require(incidences > 0, 'empty training CSR unsupported for this workload')
    pages = np.memmap(files['coorder_pages.u64'], mode='r', dtype='<u8', shape=(all_i,))
    frequency = np.zeros(total, dtype=np.uint32)
    maxrow = 0
    for q in range(TRAIN):
        row = np.asarray(pages[int(offsets[q]):int(offsets[q + 1])])
        maxrow = max(maxrow, len(row))
        unique = np.unique(row)
        require(len(unique) == len(row), 'duplicate page in training row ' + str(q))
        file_ids = unique >> np.uint64(38)
        local = unique & np.uint64((1 << 38) - 1)
        require(np.all(file_ids < 2), 'unknown namespace in training row')
        for f in (0, 1):
            selected = local[file_ids == f]
            require(np.all(selected < lengths[f]), 'page outside audited file extent')
        dense = local + np.where(file_ids == 1, np.uint64(lengths[0]), np.uint64(0))
        # Unique within row: advanced indexing increments each slot exactly once.
        frequency[dense] += 1
    del pages, row, unique, file_ids, local, selected, dense
    hist = np.zeros(TRAIN + 1, dtype=np.int64)
    quotas = np.zeros(256, dtype=np.int64)
    per_file = []
    base = 0
    for length in lengths:
        count = 0
        for lo in range(0, length, CHUNK):
            values = frequency[base + lo:base + min(length, lo + CHUNK)]
            hist += np.bincount(values, minlength=TRAIN + 1)
            local_touched = np.flatnonzero(values) + lo
            count += len(local_touched)
            quotas += np.bincount(local_touched % 256, minlength=256)
        per_file.append(count)
        base += length
    touched = sum(per_file)
    require(int(hist[1:].sum()) == touched and sum(f * int(n) for f, n in enumerate(hist)) == incidences
            and int(quotas.sum()) == touched, 'histogram/quota accounting')
    maxfreq = max(f for f in range(1, TRAIN + 1) if hist[f])
    cost_bound = (maxrow * 1024 + incidences) * 1000000 + touched
    # Hypothetical future fit lifetimes: only train sorted uint32 CSR/offsets,
    # no frequency array, namespace/serving arrays, masks or eval payload retained.
    resident_inputs = 4 * incidences + 8 * (TRAIN + 1)
    numpy_fixed_audit = 4 * total + 16 * total + total + 8 * TRAIN * 256 + 8 * maxfreq * 256
    screen = resident_inputs + 480 * touched + 16 * incidences + numpy_fixed_audit + 2 * GIB
    out = dict(complete=True, scope='Training-only metadata; no fit or eval outcome analysis',
        fit_authorized=False, independent_B_audit_required_before_fit=True,
        bindings=dict(complete=args.complete_sha256, launch=args.launch_sha256,
                      membership=args.membership_sha256, inventory=args.inventory_sha256,
                      source=self_sha_at_entry, output_files=verified,
                      csr_stat_snapshots=input_snapshots),
        Q=TRAIN, I=incidences, P=touched, S=total, max_row_pages=maxrow, max_page_frequency=maxfreq,
        frequency_histogram_including_zero=hist.tolist(), touched_per_file=per_file,
        decoded_bank_touched_quotas=quotas.tolist(), legacy_cost_python_int_bound=cost_bound,
        legacy_cost_sentinel_safe=cost_bound < 10 ** 15,
        work=dict(page_placement_decisions=touched, max_and_sum_reductions_each=touched,
                  local_copy_payload_bytes=2048 * incidences, largest_local_copy_bytes=2048 * maxfreq,
                  note='Additional sorting, updates, reductions and Python overhead not timed'),
        future_fit_allowance=dict(resident_input_bytes=resident_inputs,
            assumed_inputs='Only sorted TRAIN uint32 pages and uint64 offsets; this script does not export them',
            excluded_destroyed_before_fit='frequency, namespace and serving-order arrays, masks, eval arrays',
            numpy_fixed_and_audit_bytes=numpy_fixed_audit,
            numpy_formula='4*S directory +16*S uint64 audit temporaries +S bool +8*Q*256 load +2048*maxfreq local',
            python_safety_allowance_bytes=480 * touched + 16 * incidences,
            allocator_headroom_bytes=2 * GIB, total_bytes=screen,
            budgets={str(g): dict(budget_bytes=g * GIB, headroom_bytes=g * GIB - screen,
                                 conservative_screen_fits=screen <= g * GIB) for g in (16, 24)},
            disclaimer='Uncalibrated conservative allowance, NOT measured fit RSS or success guarantee; machine availability and audit PASS remain separate gates'),
        preflight=dict(frequency_array_bytes=4 * total, sequential_hash_bytes=sum(x.stat().st_size for x in files.values()),
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       wall_seconds=time.monotonic() - start, machine=read_machine()))
    for path, expected in ((cpath, args.complete_sha256), (lpath, args.launch_sha256),
                           (args.membership, args.membership_sha256), (args.inventory, args.inventory_sha256)):
        require(sha(path) == expected, 'metadata changed during preflight')
    for name, path in files.items():
        require(file_snapshot(path) == input_snapshots[name], 'CSR stat changed during preflight: ' + name)
    require(sha(__file__) == self_sha_at_entry, 'source changed during preflight')
    with args.output.open('x') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    signal.alarm(0)


if __name__ == '__main__':
    main()
