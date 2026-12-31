"""IVF-RaBitQ and FusionANNS Algorithm 1 on the same GPU candidate source.

From the repo root, source scale256/strongdram/env.sh first. Physically separate
all fixture copies from timed GPU/software stages. One microbatch at a time.
"""
import argparse
import csv
import hashlib
import mmap
import sys
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

SCALE = Path(__file__).resolve().parents[1] / 'scale256'
sys.path.insert(0, str(SCALE / 'cube_scale'))
sys.path.insert(0, str(SCALE / 'stream30'))
from stages import AddressCapture, Monitor
from direct_fixture import HostPages
sys.path.insert(0, str(SCALE / "delta30"))
from online import AuditPages
from phase_trace import SyncTrace
from service import small
from spill import Spill
from run import recall
import media

OUT = Path('build/tier-frontier/ivf')
BATCH = 4
TOP = 256
K = 10


class ResidentFixture:
    """Keep the union of real (off-clock) payloads in contiguous anonymous host RAM."""
    def __init__(self, source, count):
        self.source = source
        self.lookup = np.full(count, -1, 'i4')
        shape = source.corpus.shape
        # Untouched slots are only virtual address space. Actual pages grow from slot zero.
        self.data = np.empty(shape, source.corpus.dtype)
        self.used = 0

    def __getitem__(self, ids):
        slots = self.lookup[ids]
        missing = slots < 0
        if np.any(missing):
            pages = np.unique(ids[missing])
            end = self.used + len(pages)
            self.data[self.used:end] = self.source[pages]
            self.lookup[pages] = np.arange(self.used, end, dtype='i4')
            self.used = end
            slots = self.lookup[ids]
        return self.data[slots]


def candidates(endpoint, start, probe):
    b = BATCH
    endpoint.hbf.calls.clear()
    endpoint.stream.stamps.clear()
    tick = perf_counter_ns()
    ids_gpu, _ = endpoint.search(start, b, probe, TOP)
    ids = ids_gpu.get()
    stop = perf_counter_ns()
    stages = np.diff([tick, *endpoint.stream.stamps, stop])[::2] / 1e6
    if ids.min() < 0 or ids.max() >= endpoint.count * 1_000_000:
        raise ValueError("native candidate outside corpus")
    return ids, stages, list(endpoint.hbf.calls)


def rerank(endpoint, ids, width, beta):
    b = BATCH
    tick = perf_counter_ns()
    # Each request's raw-vector page table stays active across feedback rounds.
    addresses = []
    stamps = []
    scanned = np.zeros((b,), 'i4')
    exact = cp.full((b, TOP), cp.inf, dtype='f4')
    stable = np.zeros(b, 'i4')
    active = np.ones(b, bool)
    previous = np.full((b, K), -1, 'i8')
    loaded = np.empty(0, 'i4')
    limit = -width if width < 0 else TOP
    width = abs(width)
    for lo in range(0, limit, width):
        hi = min(limit, lo + width)
        block = ids[:, lo:hi]
        physical = block // 4
        needed = np.unique(physical[active]).astype('i4')
        fresh = np.setdiff1d(needed, loaded, assume_unique=True)
        first = len(loaded)
        loaded = np.concatenate((loaded, fresh))
        # loaded preserves arrival order since that order determines staging slots.
        index = np.argsort(loaded)
        slot = np.full(block.shape, -1, 'i4')
        positions = index[np.searchsorted(loaded[index], physical[active])]
        slot[active] = 4 * positions + block[active] % 4
        gpu_slot = cp.asarray(slot)
        cp.cuda.Stream.null.synchronize()
        stamps.append(perf_counter_ns())
        n = len(fresh)
        if n:
            endpoint.host[:n] = endpoint.raw[fresh]
            endpoint.stage[first:first+n].set(endpoint.host[:n])
        cp.cuda.Stream.null.synchronize()
        stamps.append(perf_counter_ns())
        addresses.append(fresh)
        part = cp.full(block.shape, cp.inf, dtype='f4')
        endpoint.l2((hi-lo, b), (32,), (endpoint.stage, gpu_slot, endpoint.gq, part, np.int32(hi-lo)))
        exact[:, lo:hi] = part
        top = cp.argsort(exact, axis=1)[:, :K].get()
        answer = np.take_along_axis(ids, top, axis=1)
        scanned[active] += hi-lo
        if hi == limit:
            break
        # A change of <=1 ID out of the top 10 constitutes a stable round.
        changed = K - (answer[:, :, None] == previous[:, None, :]).any(2).sum(1)
        stable = np.where(changed <= 1, stable + 1, 0)
        active &= stable < beta
        if not np.any(active):
            break
        previous = answer
    stop = perf_counter_ns()
    stages = np.diff([tick, *stamps, stop])[::2] / 1e6
    if len(stages) != len(addresses) + 1 or not (stages >= 0).all():
        raise RuntimeError('invalid stage boundaries')
    return answer, stages, addresses, scanned


def collect(endpoint, opts):
    truths = endpoint.truth[256:256+opts.n, :K]
    if opts.size == 1:
        expected = np.load('build/laion-ivf/graph-v1/truth.npy')[:opts.n, :K]
        assert np.array_equal(np.sort(expected), np.sort(truths))
    rng = np.random.default_rng(730)
    groups = opts.n // BATCH
    results = {(p, w): [] for p in opts.probes for w in opts.widths}
    # Warm candidate kernels at every search depth and both exact execution paths.
    for p in opts.probes:
        for i in range(0, 32, BATCH):
            ids, _, _ = candidates(endpoint, i, p)
            for w in opts.widths:
                rerank(endpoint, ids, w, opts.beta)
    if opts.prewarm and opts.size == 30:
        for p in opts.probes:
            for row in range(groups):
                ids, _, _ = candidates(endpoint, 256 + row*BATCH, p)
                endpoint.raw[np.unique(ids//4)]
        print('primed raw/cold host pages',endpoint.raw.used,endpoint.ext.used,flush=True)
    for rep in range(opts.repeat):
        trials = [(p, row) for p in opts.probes for row in range(groups)]
        rng.shuffle(trials)
        for p, row in trials:
            ids, scan_stages, cold = candidates(endpoint, 256 + row*BATCH, p)
            for width in rng.permutation(opts.widths):
                ans, rr_stages, raw, scored = rerank(endpoint, ids, width, opts.beta)
                times = np.r_[scan_stages[:-1], scan_stages[-1] + rr_stages[0], rr_stages[1:]]
                results[p,width].append((rep, row, ans, times, cold + raw, scored, ids))
        print('completed randomized pass', rep+1, 'of', opts.repeat, flush=True)
    endpoint.memory()
    for (p, width), items in results.items():
        name = f'{opts.size}m.p{p}.w{width}.n{opts.n}'
        result = OUT / (name+'.npz')
        records = sorted(items, key=lambda item: item[:2])
        max_stages = max(len(item[3]) for item in records)
        times = np.zeros((len(records), max_stages))
        offsets = [0]
        pages = []
        for row, (_, _, _, stages, addrs, _, _) in enumerate(records):
            times[row, :len(stages)] = stages
            for j in range(max_stages):
                a = addrs[j] if j < len(addrs) else np.empty(0, 'i4')
                pages.append(a)
                offsets.append(offsets[-1] + len(a))
        repeats_truth = np.tile(truths, (opts.repeat,1))
        answers = np.concatenate([x[2] for x in records])
        all_ids = np.concatenate([x[6] for x in records])
        repeated_ids = (np.diff(np.sort(all_ids, axis=1),axis=1) == 0).sum(1)
        np.savez_compressed(result, answers=answers, candidates=all_ids, gpu_sw_ms=times,
                            pages=np.concatenate(pages), offsets=np.asarray(offsets),
                            scanned=np.concatenate([x[5] for x in records]),
                            recall=recall(answers, repeats_truth), peak_gib=endpoint.peak/(1<<30),
                            beta=opts.beta, repeat=opts.repeat, duplicates=repeated_ids.sum())
        print(name, float(recall(answers, repeats_truth)), times.sum(1).mean(), 'duplicates',
              int(repeated_ids.sum()), flush=True)


def report():
    rows = []
    source_digests = {}
    for path in sorted(OUT.glob('*m.p*.w*.n*.npz')):
        size, p, width, n = [int(x.strip('mpwn')) for x in path.stem.split('.')]
        with np.load(path) as f:
            compute = f['gpu_sw_ms']
            flat = f['pages']
            offsets = f['offsets']
            S = compute.shape[1]
            needs = []
            for i in range(len(compute)):
                a = i * S
                needs.append([flat[offsets[a+j]:offsets[a+j+1]] for j in range(S)])
            trace = media.prepare(compute, [[None]*S for _ in needs], needs)
            service = media.isolate(trace, prefetch=False)['service_ms']
            repeat = int(f['repeat'])
            digest = hashlib.sha256(f['candidates'].tobytes()).hexdigest()
            key = (size, p, n)
            if digest != source_digests.setdefault(key, digest):
                raise ValueError(f'candidate mismatch between rerankers for {key}')
            repeats_qps = n*1000/service.reshape(repeat, -1).sum(1)
            row = dict(size_m=size, method=(f'IVF-RaBitQ fixed {abs(width)}' if width == TOP or width < 0
                                    else 'FusionANNS stopping on IVF-RaBitQ'),
                       nprobe=p, width=width, beta=int(f['beta']), n=n, repeat=repeat, batch=BATCH, duplicate_candidates=int(f['duplicates']),
                       recall=float(f['recall']), qps=n*repeat/(service.sum()/1000),
                       pages_per_query=len(flat)/(n*repeat), e2e_gbps=len(flat)*4096/(service.sum()*1e6),
                       candidates_scored=f['scanned'].mean(),
                       gpu_sw_ms=compute.sum(1).mean(), device_wait_ms=(service-compute.sum(1)).mean(),
                       mean_ms=service.mean(), p99_ms=np.percentile(service,99),
                       min_run_qps=min(repeats_qps), max_run_qps=max(repeats_qps), peak_gib=float(f['peak_gib']))
            rows.append(row)
    with (OUT / 'ivf.csv').open('w') as fd:
        writer = csv.DictWriter(fd, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, choices=[1,30], default=1)
    parser.add_argument('--n', type=int, default=1024)
    parser.add_argument('--probes', type=int, nargs='+', default=[4, 12, 24, 64])
    parser.add_argument('--widths', type=int, nargs='+', default=[256,32,-96])
    parser.add_argument('--beta', type=int, default=2)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--prewarm', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--report', action='store_true')
    opts = parser.parse_args()
    OUT = opts.output
    OUT.mkdir(exist_ok=True, parents=True)
    if not opts.report:
        assert 0 < opts.n <= 1024 and opts.n % BATCH == 0
        monitor = Monitor()
        monitor.wait_idle()
        endpoint = small(1) if opts.size == 1 else Spill(30)
        endpoint.hbf = AddressCapture()
        endpoint.stream = SyncTrace(endpoint.stream)
        endpoint.raw._mmap.madvise(mmap.MADV_RANDOM)
        if opts.size == 30:
            endpoint.ext._mmap.madvise(mmap.MADV_RANDOM)
            endpoint.raw = AuditPages(HostPages('raw'), endpoint.raw)
            endpoint.ext = AuditPages(HostPages('cold'), endpoint.ext)
        if opts.prewarm:
            if opts.size == 30:
                endpoint.raw = ResidentFixture(endpoint.raw, 30_000_000//4)
                endpoint.ext = ResidentFixture(endpoint.ext, 30_000_000//8)
            else:
                endpoint.raw = np.array(endpoint.raw)
        try:
            collect(endpoint, opts)
        finally:
            monitor.finish()
        if any(other for _, other in monitor.samples):
            raise RuntimeError("another GPU process appeared during measurement")
    report()


if __name__ == '__main__':
    main()
