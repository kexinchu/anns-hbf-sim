"""Time one GPU-resident FP32 list-scoring kernel for the frozen B32 routing comparison."""
import argparse
import fcntl
import json
from pathlib import Path

import cupy as cp
import numpy as np

from batch_shared_probes import BATCH, BOOTSTRAP_SEED, POINTS, read_geometry, sha

# Eight warps score eight rows per block. Each warp loads one 512-D FP32 row,
# then evaluates it against all interested queries, depositing only actual scores.
KERNEL = r"""
extern "C" __global__
void scan(const float *base, const float *queries, const int *cells,
          const int *tile_rows, const int *starts, const unsigned int *masks,
          const int *output_begins, float *scores) {
    const int cell = cells[blockIdx.x];
    const int lane = threadIdx.x % 32;
    const int row = tile_rows[blockIdx.x] + threadIdx.x / 32;
    const int size = starts[cell + 1] - starts[cell];
    if (row >= size) return;
    const float *x = base + (long long)(starts[cell] + row) * 512;
    float coordinate[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) coordinate[i] = x[32 * i + lane];
    #ifdef PER_TILE_GROUP
    const int group = blockIdx.x;
    #else
    const int group = cell;
    #endif
    unsigned int remaining = masks[group];
    int target = output_begins[group] + row;
    while (remaining) {
        const int query = __ffs(remaining) - 1;
        float partial = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float dx = coordinate[i] - queries[query * 512 + i * 32 + lane];
            partial = fmaf(dx, dx, partial);
        }
        for (int stride = 16; stride > 0; stride /= 2)
            partial += __shfl_down_sync(0xffffffff, partial, stride);
        if (lane == 0) scores[target] = partial;
        remaining &= remaining - 1;
        target += size;
    }
}
"""


def plan(top, eligible, sizes, starts):
    masks = np.zeros(len(sizes), dtype=np.uint32)
    for qid, cells in enumerate(top):
        masks[cells[eligible[qid]]] |= np.uint32(1 << qid)
    counts = np.array([int(value).bit_count() for value in masks])
    begins = np.r_[0, np.cumsum(counts * sizes)].astype('i4')
    tiles = np.where(counts, (sizes + 7) // 8, 0)
    cells = np.repeat(np.arange(len(sizes)), tiles).astype('i4')
    tile_rows = (8 * (np.arange(len(cells)) - np.repeat(np.cumsum(tiles)-tiles, tiles))).astype('i4')
    out = cp.empty(int(begins[-1]), dtype=cp.float32)
    launch = tuple(map(cp.asarray, [cells, tile_rows, starts, masks, begins[:-1]])) + (out,)
    return len(cells), launch, masks, begins


def check_scores(scores, masks, begins, starts, ids, truth, queries, base):
    distances = [[] for _ in range(BATCH)]
    candidates = [[] for _ in range(BATCH)]
    for cell in np.flatnonzero(masks):
        positions = slice(starts[cell], starts[cell+1])
        width = starts[cell+1] - starts[cell]
        offset = begins[cell]
        for query in range(BATCH):
            if int(masks[cell]) & (1 << query):
                actual = scores[offset:offset+width]
                # Compare first candidate of every (query, list) pair to CPU float64.
                diff = base[starts[cell]].astype('f8') - queries[query]
                np.testing.assert_allclose(actual[0], np.dot(diff, diff), rtol=2e-6, atol=1e-7)
                distances[query].append(actual)
                candidates[query].append(ids[positions])
                offset += width
        assert offset == begins[cell+1]
    hits = 0
    for query in range(BATCH):
        all_scores, all_ids = np.concatenate(distances[query]), np.concatenate(candidates[query])
        top = np.argpartition(all_scores, 9)[:10]
        # Include every candidate at the cutoff to order FP32 ties by original ID.
        contenders = np.flatnonzero(all_scores <= all_scores[top].max())
        order = np.lexsort((all_ids[contenders], all_scores[contenders]))[:10]
        hits += np.isin(all_ids[contenders[order]], truth[query]).sum()
    return int(hits)


def score_batch(top, selections, sizes, starts, queries, truth, labels, base, by_slot,
                gpu_base, scan, rng, repeats):
    plans = [plan(top, mask, sizes, starts) for mask in selections]
    gpu_q = cp.asarray(queries)

    def launch(i):
        grid, data, _, _ = plans[i]
        scan((grid,), (256,), (gpu_base, gpu_q) + data)

    # All policies use the same kernel, output format and warm-up order reversal.
    count = len(plans)
    for i in list(range(count)) + list(reversed(range(count))):
        launch(i)
    cp.cuda.get_current_stream().synchronize()
    times = [[] for _ in plans]
    for _ in range(repeats):
        for i in rng.permutation(count):
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            launch(i)
            end.record()
            end.synchronize()
            times[i].append(float(cp.cuda.get_elapsed_time(start, end)))
    outcomes = []
    for i, (_, data, masks, begins) in enumerate(plans):
        hits = check_scores(data[-1].get(), masks, begins, starts, by_slot, truth, queries, base)
        visible = (top[:, :, None] == labels[truth][:, None, :]) & selections[i][:, :, None]
        outcomes.append(dict(hits=hits, geometric_hits=int(visible.sum()), ms=times[i],
                             unique_rows=int(sizes[masks != 0].sum()), scored_rows=int(begins[-1])))
    return outcomes


def run(args):
    sizes, rotation, centers, labels = read_geometry(args.archive)
    paths = ['data/query.npy', 'data/truth.npy', 'layout-v1/base-cluster.npy', 'layout-v1/slot-by-id.npy',
             'data/ivf1024-rabitq7.bin']
    hashes = {path: sha(args.archive/path) for path in paths}
    all_q, truth, base, slots = [np.load(args.archive/path, mmap_mode='r') for path in paths[:4]]
    by_slot = np.argsort(slots)
    nprobe, first, ceiling = next(p for p in POINTS if p[0] == args.nprobe)
    q = np.asarray(all_q[:args.batches*BATCH])
    ranks = np.argsort(np.square(centers).sum(1) - 2 * ((q @ rotation) @ centers.T), kind='stable')[:, :ceiling]
    starts = np.r_[0, sizes.cumsum()].astype('i4')
    gpu_base = cp.asarray(base)
    scan = cp.RawKernel(KERNEL, 'scan', options=('--std=c++11',))
    scan.compile()
    rng = np.random.default_rng(72119)
    records = []
    for b in range(args.batches):
        rows = slice(b*BATCH, (b+1)*BATCH)
        top = ranks[rows]
        fixed = np.zeros_like(top, dtype=bool)
        fixed[:, :nprobe] = True
        shared = np.isin(top, np.unique(top[:, :first]))
        selections = [fixed, shared]
        outcomes = score_batch(top, selections, sizes, starts, q[rows], truth[rows], labels, base,
                               by_slot, gpu_base, scan, rng, args.repeats)
        records.append(dict(batch=b, fixed=outcomes[0], shared=outcomes[1]))
    per_batch = np.array([[np.median(row[key]['ms']) for key in ('fixed','shared')] for row in records])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(records), size=(4000, len(records)))
    boot = per_batch[draws].mean(axis=1)
    hits = {key:sum(row[key]['hits'] for row in records) for key in ('fixed','shared')}
    geom = {key:sum(row[key]['geometric_hits'] for row in records) for key in ('fixed','shared')}
    props = cp.cuda.runtime.getDeviceProperties(0)
    return dict(device=props['name'].decode(), cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                cupy=cp.__version__, repeats=args.repeats, batches=args.batches, batch_size=BATCH,
                nprobe=nprobe, shared_first=first, shared_ceiling=ceiling, random_order_seed=72119,
                bootstrap_seed=BOOTSTRAP_SEED, input_hashes=hashes, hits=hits, geometric_hits=geom,
                mean_batch_median_ms=per_batch.mean(0).tolist(),
                shared_divided_by_fixed_time=float(per_batch[:,1].sum()/per_batch[:,0].sum()),
                paired_time_ratio_95=np.quantile(boot[:,1]/boot[:,0], [0.025,0.975]).tolist(),
                records=records, notes=[
                    'CUDA events time one FP32 exact squared-L2 scoring kernel. The same kernel and list layout '
                    'serve both plans, including list reuse across queries. Includes writing every selected pair score.',
                    'Excludes queueing, query routing, preparing metadata, transfers and top-k selection. '
                    'Physical DRAM counters and full search timings are not measured.',
                    'Two untimed launches of each plan per batch; measured repetitions use random fixed/shared order. '
                    'Mean of batch medians; paired percentile interval resamples batches.',
                    'Every scored (query,list) has one coordinate-vector distance checked against CPU float64. '
                    'Every result top10 computed outside timing from actual GPU scores, ties ordered by original ID.'
                ])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--nprobe', type=int, choices=[point[0] for point in POINTS], default=10)
    p.add_argument('--batches', type=int, default=32)
    p.add_argument('--repeats', type=int, default=7)
    args = p.parse_args()
    if not 1 <= args.batches <= 32 or args.repeats < 1:
        p.error('supply 1..32 batches and at least one repeat')
    with (args.archive/'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
