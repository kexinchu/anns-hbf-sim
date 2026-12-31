"""Replay learned independent, single-sponsor and joint IVF routing in a common CUDA scanner."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from batch_joint_probes import CEILING, FIXED, choose, costs, fit_gains, predict_gains, route
from batch_shared_probes import BATCH, BOOTSTRAP_SEED, read_geometry, sha
from batch_shared_probes_cuda import KERNEL, score_batch

POLICIES = ('independent', 'single_sponsor', 'joint')


def run(args):
    sizes, rotation, centers, labels = read_geometry(args.archive)
    paths = ['graph-v1/query.npy', 'graph-v1/truth.npy', 'data/query.npy', 'data/truth.npy',
             'layout-v1/base-cluster.npy', 'layout-v1/slot-by-id.npy', 'data/ivf1024-rabitq7.bin']
    fingerprints = {path:sha(args.archive / path) for path in paths}
    train_q, train_truth, q, truth, base, slots = [np.load(args.archive/path, mmap_mode='r') for path in paths[:6]]
    by_slot = np.argsort(slots)
    train_lists, train_gaps = route(train_q, rotation, centers)
    train_targets = (train_lists[:, :, None] == labels[train_truth][:, None, :]).sum(axis=2)
    model = fit_gains(train_gaps, train_targets)
    ranks, gaps = route(q, rotation, centers)
    gains = predict_gains(model, gaps)
    reference = json.loads(args.reference.read_text())
    starts = np.r_[0, sizes.cumsum()].astype('i4')
    gpu_base = cp.asarray(base)
    scan = cp.RawKernel(KERNEL, 'scan', options=('--std=c++11',))
    scan.compile()
    rng = np.random.default_rng(72119)
    host_rng = np.random.default_rng(62951)
    records = []
    for b in range(len(q)//BATCH):
        rows = slice(b*BATCH, (b+1)*BATCH)
        top = ranks[rows]
        value = gains[rows]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, top.shape)
        budget = costs(fixed, top, sizes)[2]
        masks = [choose(policy, top, value, sizes, budget)[0] for policy in POLICIES]
        host_time = [[] for policy in POLICIES]
        for _ in range(args.repeats):
            for i in host_rng.permutation(len(POLICIES)):
                start = perf_counter_ns()
                _ = choose(POLICIES[i], top, value, sizes, budget)
                host_time[i].append((perf_counter_ns()-start)/1e6)
        output = score_batch(top, masks, sizes, starts, q[rows], truth[rows], labels, base,
                             by_slot, gpu_base, scan, rng, args.repeats)
        for i, (name, record) in enumerate(zip(POLICIES, output)):
            coverage, _, reads, scores, _ = reference['batches'][name][b]
            assert record['hits'] == record['geometric_hits'] == round(coverage * BATCH * 10)
            assert record['unique_rows'] == round(reads * BATCH)
            assert record['scored_rows'] == round(scores * BATCH)
            record['host_select_ms'] = host_time[i]
        records.append(dict(zip(POLICIES, output)))
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(len(records), size=(4000,len(records)))
    result = {}
    for metric in ('ms', 'host_select_ms'):
        typical = np.array([[np.median(r[key][metric]) for key in POLICIES] for r in records])
        ave = typical.mean(axis=0)
        boot = typical[samples].mean(axis=1)
        pairs = {}
        for i, name in enumerate(POLICIES[:-1]):
            pairs['joint_divided_by_'+name] = dict(ratio=float(ave[-1]/ave[i]),
                ci95=np.quantile(boot[:, -1]/boot[:, i], (0.025,0.975)).tolist())
        result[metric] = dict(mean_batch_median=dict(zip(POLICIES, ave)), paired_ratios=pairs)
    hits = {name:sum(row[name]['hits'] for row in records) for name in POLICIES}
    return dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), cupy=cp.__version__,
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), repeats=args.repeats, batches=len(records),
                batch_size=BATCH, reference=str(args.reference), reference_sha256=sha(args.reference),
                input_sha256=fingerprints, hits=hits, random_order_seed=72119, host_random_order_seed=62951,
                bootstrap_seed=BOOTSTRAP_SEED, measurements=result, records=records,
                notes=['All policies rerun the original planner. Each per-batch CUDA top10 count, unique-row count '
                       'and score count agrees with the archived CPU reference.',
                       'CUDA events time one FP32 exact L2 score kernel, including writes. B32 vector fetches '
                       'are merged within list for every policy. The 1M x 512 FP32 base is list-packed in device RAM.',
                       'Host select time separately measures the unoptimized Python choose() including construction '
                       'of its opening statistics once ranks, expected gains and budget are supplied.',
                       'GPU and CPU numbers exclude centroid routing, prediction, generating device layout, '
                       'transfers, top-k and queueing. They are not end-to-end latency.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('supply at least one repeat')
    with (args.archive/'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
