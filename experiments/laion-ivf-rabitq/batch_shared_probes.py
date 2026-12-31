"""Compare independent and shared IVF routing on identical B32 batches, before GPU execution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BATCH = 32
# Frozen from exploratory measurements on all 4,096 graph-v1 queries.
# Entries are (independent nprobe, mandatory probes per query, maximum allowed rank).
POINTS = ((10, 8, 32), (24, 16, 64), (74, 40, 160))
ORDER_SEEDS = (11, 29, 73)
BOOTSTRAP_SEED = 483902
METRICS = ('top10_coverage', 'fraction_with_all_10', 'unique_loaded_rows_per_query', 'scored_rows_per_query')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_geometry(root):
    # Prefix of the pinned IVFGPU::save format in graph_hbf_ab.ivf_file_arrays.
    # The archive also supplies the original-ID -> packed-slot permutation,
    # grouped by IVF list. Neither the CUDA runtime nor quantized scores are used.
    path = root / 'data/ivf1024-rabitq7.bin'
    with path.open('rb') as stream:
        rows, dim, lists, extra = map(int, np.fromfile(stream, '<u8', 4))
        assert (rows, dim, lists, extra) == (1_000_000, 512, 1024, 6)
        stream.seek(41)
        sizes = np.fromfile(stream, '<u8', lists).astype('i8')
        assert sizes.sum() == rows and stream.read(1) == b'\0'
        rotation = np.fromfile(stream, '<f4', dim * dim).reshape(dim, dim)
        centers = np.fromfile(stream, '<f4', lists * dim).reshape(lists, dim)
    slot_file = root / 'layout-v1/slot-by-id.npy'
    slots = np.load(slot_file)
    assert np.array_equal(np.sort(slots), np.arange(rows))
    labels = np.repeat(np.arange(lists), sizes)[slots]
    return sizes, rotation, centers, labels


def compare_batches(ranks, hits, sizes, fixed, first, ceiling):
    groups = len(ranks) // BATCH
    assert groups * BATCH == len(ranks) and first < fixed <= ceiling
    observations = np.empty((groups, 2, len(METRICS)))
    better = worse = 0
    for group in range(groups):
        rows = slice(group * BATCH, (group + 1) * BATCH)
        top = ranks[rows, :ceiling]
        available = np.unique(top[:, :first])
        eligible = np.isin(top, available)
        # Own first probes always participate even if no other query opens them.
        # A later probe can only match another query's mandatory lists.
        assert eligible[:, :first].all()
        matched = hits[rows, :ceiling]
        h0 = matched[:, :fixed].sum(axis=1)
        h1 = (matched * eligible).sum(axis=1)
        better += int((h1 > h0).sum())
        worse += int((h1 < h0).sum())
        fixed_cells = top[:, :fixed]
        observations[group, 0] = (h0.mean()/10, (h0 == 10).mean(),
                                  sizes[np.unique(fixed_cells)].sum()/BATCH, sizes[fixed_cells].sum()/BATCH)
        observations[group, 1] = (h1.mean()/10, (h1 == 10).mean(),
                                  sizes[available].sum()/BATCH, sizes[top[eligible]].sum()/BATCH)
    return observations, better, worse


def summarize(data, better, worse, samples):
    # Resample blocks of 32 together. This preserves the dependence induced by
    # sharing and uses identical bootstrap draws for both policies and all costs.
    mean = data.mean(axis=0)
    delta = data[:, 1] - data[:, 0]
    draw = delta[samples].mean(axis=1)
    interval = np.quantile(draw, [0.025, 0.975], axis=0).T.tolist()
    ratios = draw[:, 3] / -draw[:, 2]
    assert np.all(draw[:, 2] < 0)
    counts = len(data) * BATCH
    return dict(fixed=dict(zip(METRICS, mean[0])), shared=dict(zip(METRICS, mean[1])),
                delta_shared_minus_fixed=dict(zip(METRICS, mean[1]-mean[0])),
                paired_percentile_95=dict(zip(METRICS, interval)),
                extra_scores_per_saved_row=float(delta[:, 3].sum() / -delta[:, 2].sum()),
                paired_ratio_95=np.quantile(ratios, [0.025, 0.975]).tolist(),
                better_queries=better, equal_queries=counts-better-worse, worse_queries=worse)


def evaluate(ranks, hits, sizes, resamples):
    n = len(ranks)
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(n//BATCH, size=(resamples, n//BATCH))
    orders = {'archive': np.arange(n)}
    for seed in ORDER_SEEDS:
        orders[f'shuffle_{seed}'] = np.random.default_rng(seed).permutation(n)
    results = {}
    for name, order in orders.items():
        results[name] = {}
        for fixed, first, ceiling in POINTS:
            data, better, worse = compare_batches(ranks[order], hits[order], sizes, fixed, first, ceiling)
            results[name][f'{fixed}_vs_{first}_{ceiling}'] = summarize(data, better, worse, samples)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--resamples', type=int, default=4000)
    args = parser.parse_args()
    if args.resamples < 100:
        parser.error('--resamples must be at least 100')
    sizes, rotation, centers, labels = read_geometry(args.archive)
    report = dict(batch=BATCH, points=POINTS, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=args.resamples,
                  notes=[
                      'Each query always scans its first mandatory lists. It may additionally score rows from '
                      'already-open lists ranked within its ceiling. No waiting or fetch outside the current batch.',
                      'Both policies load every selected list once per batch, including lists requested by a single '
                      'query; no cross-batch caching. Loaded rows = sum of lengths of the union of selected lists. '
                      'Scored rows = sum of lengths over selected (query,list) pairs.',
                      'Top10 coverage uses full-corpus truth IDs whose assigned lists are scanned, equivalent to '
                      'exact in-list scoring with consistent ties. No quantization, memory traffic, or latency timing.',
                      'Full 4096 and its first/second halves were seen in aggregate in exploratory analysis. '
                      'The supplemental 1024 query set was not used to select the frozen points.',
                      'Bootstrap resamples whole batches with replacement within each dataset and order; intervals '
                      'are conditional on this grouping. Shuffles are sensitivity checks, not independent replicates.'
                  ], inputs={}, evaluations={})
    for path in ('data/ivf1024-rabitq7.bin', 'layout-v1/slot-by-id.npy'):
        report['inputs'][path] = sha(args.archive / path)
    hashes = {}
    max_probes = max(point[2] for point in POINTS)
    for source in ('graph-v1', 'data'):
        paths = [Path(source) / name for name in ('query.npy', 'truth.npy')]
        queries, truth = [np.load(args.archive / path) for path in paths]
        assert truth.shape == (len(queries), 10) and np.all((truth >= 0) & (truth < len(labels)))
        for path in paths:
            report['inputs'][str(path)] = sha(args.archive / path)
        hashes[source] = {hashlib.sha256(row.tobytes()).digest() for row in queries}
        d2 = np.square(centers).sum(axis=1) - 2 * ((queries @ rotation) @ centers.T)
        ranks = np.argsort(d2, kind='stable')[:, :max_probes]
        hits = (ranks[:, :, None] == labels[truth][:, None, :]).sum(axis=2)
        if source == 'graph-v1':
            observed = np.load(args.archive / source / 'ivf-b1-i24-p40-s0-n4096.npy')
            assert np.all((labels[observed][:, :, None] == ranks[:, None, :40]).any(axis=2))
            half = len(queries)//2
            splits = {'exploratory_full4096': slice(None), 'first2048': slice(half),
                      'second2048': slice(half, None)}
        else:
            splits = {'separate1024': slice(None)}
        for name, selection in splits.items():
            report['evaluations'][name] = evaluate(ranks[selection], hits[selection], sizes, args.resamples)
    report['distinct_query_vectors'] = {name:len(value) for name, value in hashes.items()}
    report['identical_vectors_between_sources'] = len(hashes['graph-v1'] & hashes['data'])
    assert report['identical_vectors_between_sources'] == 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
