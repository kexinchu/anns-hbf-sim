"""RUMMY-style within-batch sharing of IVF full-list reads and double-buffered scans.

From the repository root source scale256/strongdram/env.sh. Run rummy_pack.py first.
The GPU processes original LAION vectors. The fixture memcpy is replaced by
simulated HBF time. The service path includes routing, planning, launches and Top-10.

This adapts the batch cluster-sharing and transfer/scan pipeline from the
NSDI 2024 RUMMY paper (https://www.usenix.org/conference/nsdi24/presentation/zhang-zili-pipelining).
Reuse the tested IVF centroids, pin exact vectors to the second tier across requests,
and issue contiguous physical list groups with two 32-MiB buffers. The original
system also balances clusters, schedules transfer groups, and caches data across batches.
"""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
from rummy_pack import OUT, WORK

BATCH = 4
PAGE = 4096
CHANNELS = 16
UNITS = QD = 20000
GROUP_PAGES = 8192
TICKS_PER_MS = 3_000_000
I32 = np.int32
now = perf_counter_ns


def sense_time(page_ids):
    # All pages of a group are ready together and fit in the global QD. We issue
    # no other group until it finishes. On each channel bank occurrence j returns
    # from sense at j*20us; that wave then serializes on the 192 GB/s channel.
    assert len(page_ids) <= QD
    occupancy = np.bincount(page_ids % UNITS, minlength=UNITS).reshape(-1, CHANNELS)
    ready = np.zeros(CHANNELS, "i8")
    for level in range(1, int(occupancy.max()) + 1):
        count = (occupancy >= level).sum(axis=0)
        ready = np.where(count, np.maximum(ready, level * 60000) + count * 64, ready)
    return ready.max() / TICKS_PER_MS


class Benchmark:
    def __init__(self, size, max_probe):
        self.size = size
        self.truth = np.load(WORK / f"{size}m.gt.npy")[256:1280, :10]
        self.queries = np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
        with np.load(OUT / f"{size}m.index.npz") as f:
            self.sizes = f["sizes"]
            self.pages = (self.sizes + 3) // 4
            self.starts = np.r_[0, np.cumsum(self.pages[:-1])].astype("i4")
            labels = f["labels"]
            self.label_to_list = np.empty(size * 1_000_000, "i4")
            lists = np.repeat(np.arange(len(self.pages), dtype="i4"), 4 * self.pages)
            valid = labels >= 0
            self.label_to_list[labels[valid]] = lists[valid]
            self.labels = cp.asarray(labels)
            # Stored centers have been rotated by the shared orthogonal matrix.
            self.rot = cp.asarray(f["rotation"])
        self.cent = cp.asarray(np.load(WORK / f"{size}m.centers.npy"))
        self.norm = cp.sum(self.cent * self.cent, axis=1)
        self.raw_file = (OUT / f"{size}m.packed.f16").open("rb")
        self.raw = np.memmap(self.raw_file, dtype="f2", mode="r").reshape(-1, 512)
        self.gq = cp.empty((4, 512), "f4")
        # Two payload buffers constrain data already fetched but not yet consumed.
        self.capacity = GROUP_PAGES * 4
        self.buffers = [cp.empty((self.capacity, 512), "f2") for _ in range(2)]
        self.host_mem = cp.cuda.alloc_pinned_memory(GROUP_PAGES * PAGE)
        self.host = np.frombuffer(self.host_mem, "f2").reshape(self.capacity, 512)
        self.distance = cp.empty((4, self.capacity), "f4")
        self.max_lists = BATCH * max_probe
        self.meta = cp.empty((self.max_lists, 4), "i4")
        self.partial_d = cp.empty((BATCH, self.max_lists * 10), "f4")
        self.partial_i = cp.empty(self.partial_d.shape, "i4")
        self.out_d = cp.empty((BATCH, 10), "f4")
        self.out_i = cp.empty((BATCH, 10), "i4")
        module = cp.RawModule(
            code=Path(__file__).with_name("rummy_scan.cu").read_text(),
            options=("-std=c++11",),
        )
        self.score = module.get_function("score")
        self.top = module.get_function("top10")
        self.sync = cp.cuda.Stream.null.synchronize
        self.sync()

    def request(self, start, p):
        t = now()
        self.gq.set(self.queries[start : start + BATCH])
        dc = self.norm[None, :] - 2 * ((self.gq @ self.rot) @ self.cent.T)
        probed = cp.argpartition(dc, p - 1, axis=1)[:, :p].get()
        unique, inv = np.unique(probed.reshape(-1), return_inverse=True)
        mask = np.zeros(len(unique), "i4")
        np.bitwise_or.at(mask, inv, np.repeat(1 << np.arange(BATCH), p))
        starts = self.starts[unique]
        npage = self.pages[unique]
        lengths = self.sizes[unique]
        # Reorder by physical cluster and share each selected cluster within B4.
        offsets = np.r_[0, np.cumsum(npage)]
        meta = np.column_stack((starts * 4, lengths, mask, 4 * offsets[:-1])).astype(
            "i4"
        )
        groups = []
        lo = 0
        while lo < len(unique):
            hi = int(
                np.searchsorted(offsets, offsets[lo] + GROUP_PAGES, side="right") - 1
            )
            assert hi > lo
            meta[lo:hi, 3] -= I32(4 * offsets[lo])
            groups.append(
                (lo, hi, int(lengths[lo:hi].max()), int(offsets[hi] - offsets[lo]))
            )
            lo = hi
        self.meta[: len(unique)].set(meta)
        self.sync()
        pre = (now() - t) / 1e6
        # Bring the host-side fixture into the kernel page cache outside service timing.
        # At 30M the raw fixture exceeds available host DRAM. The event model below
        # charges each selected physical page regardless of its Linux cache state.
        if self.size == 30:
            for page, count in zip(starts, npage):
                os.posix_fadvise(
                    self.raw_file.fileno(),
                    int(page) * PAGE,
                    int(count) * PAGE,
                    os.POSIX_FADV_WILLNEED,
                )
        compute = []
        io = []
        for j, (lo, hi, max_rows, pages) in enumerate(groups):
            addresses = np.concatenate(
                [
                    np.arange(s, s + n, dtype="i4")
                    for s, n in zip(starts[lo:hi], npage[lo:hi])
                ]
            )
            io.append(sense_time(addresses))
            buf = self.buffers[j % 2]
            for ix in range(lo, hi):
                src = meta[ix, 0]
                dest = meta[ix, 3]
                count = npage[ix] * 4
                self.host[dest : dest + count] = self.raw[src : src + count]
            buf[: pages * 4].set(self.host[: pages * 4])
            self.sync()
            t = now()
            group_meta = self.meta[lo:hi]
            self.score(
                ((max_rows + 7) // 8, hi - lo),
                (256,),
                (buf, self.gq, group_meta, I32(self.capacity), self.distance),
            )
            self.top(
                (hi - lo, BATCH),
                (32,),
                (
                    self.distance,
                    self.labels,
                    group_meta,
                    I32(self.capacity),
                    I32(hi - lo),
                    I32(lo),
                    I32(self.partial_d.shape[1]),
                    np.bool_(False),
                    self.partial_d,
                    self.partial_i,
                ),
            )
            self.sync()
            compute.append((now() - t) / 1e6)
        t = now()
        self.top(
            (1, BATCH),
            (32,),
            (
                self.partial_d,
                self.partial_i,
                self.meta,
                I32(self.partial_d.shape[1]),
                I32(len(unique)),
                I32(0),
                I32(10),
                np.bool_(True),
                self.out_d,
                self.out_i,
            ),
        )
        answer = self.out_i.get()
        post = (now() - t) / 1e6
        hit = (
            (answer[:, :, None] == self.truth[start : start + BATCH, None, :])
            .any(axis=1)
            .sum(axis=1)
        )
        covered = (
            (
                probed[:, :, None]
                == self.label_to_list[self.truth[start : start + BATCH, None, :]]
            )
            .any(axis=1)
            .sum(axis=1)
        )
        # FP32 tie-breaking may differ by one at the ground-truth cutoff on exact duplicates.
        return dict(
            pre_ms=pre,
            post_ms=post,
            compute_ms=np.asarray(compute),
            io_ms=np.asarray(io),
            pages=int(npage.sum()),
            unshared_pages=int(self.pages[probed].sum()),
            hits=hit,
            eligible=covered,
            answers=answer,
            nlists=len(unique),
        )


def save(rows, size, p, n):
    records = []
    for b, row in enumerate(rows):
        io = row["io_ms"]
        gpu = row["compute_ms"]
        io_end = 0.0
        prev_compute = 0.0
        slot_free = [0.0, 0.0]
        for j, (stage_io, stage_gpu) in enumerate(zip(io, gpu)):
            io_end = max(io_end, slot_free[j % 2]) + stage_io
            prev_compute = max(prev_compute, io_end) + stage_gpu
            slot_free[j % 2] = prev_compute
        soft = row["pre_ms"] + gpu.sum() + row["post_ms"]
        total = row["pre_ms"] + prev_compute + row["post_ms"]
        records.append(
            [
                b,
                soft,
                io.sum(),
                total,
                row["pages"],
                row["unshared_pages"],
                int(row["hits"].sum()),
                int(row["eligible"].sum()),
                len(gpu),
                row["nlists"],
            ]
        )
    records = np.asarray(records)
    peak = (cp.cuda.runtime.memGetInfo()[1] - cp.cuda.runtime.memGetInfo()[0]) / (
        1 << 30
    )
    if peak > 7:
        raise RuntimeError(f"VRAM cap exceeded: {peak}")
    service = records[:, 3]
    summary = dict(
        size_m=size,
        method="RUMMY-style shared full-list scan",
        nprobe=p,
        n=n,
        batch=BATCH,
        recall=records[:, 6].sum() / (10 * n),
        qps=1000 * n / service.sum(),
        mean_ms=service.mean(),
        p99_ms=np.percentile(service, 99),
        gpu_sw_ms=records[:, 1].mean(),
        device_wait_ms=(service - records[:, 1]).mean(),
        pages_per_query=records[:, 4].sum() / n,
        unshared_pages_per_query=records[:, 5].sum() / n,
        mean_groups=records[:, 8].mean(),
        peak_gib=peak,
        GBps=records[:, 4].sum() * PAGE / (1e6 * service.sum()),
        route_eligible_recall=records[:, 7].sum() / (10 * n),
    )
    stem = OUT / f"{size}m.p{p}.n{n}"
    np.savez_compressed(
        str(stem) + ".npz",
        answers=np.concatenate([r["answers"] for r in rows]),
        batches=records,
        columns=[
            "batch",
            "gpu_sw_ms",
            "io_sum_ms",
            "service_ms",
            "pages",
            "unshared_pages",
            "hits",
            "eligible",
            "groups",
            "lists",
        ],
        pre_ms=[r["pre_ms"] for r in rows],
        post_ms=[r["post_ms"] for r in rows],
        group_offsets=np.r_[0, np.cumsum([len(r["io_ms"]) for r in rows])],
        compute_ms=np.concatenate([r["compute_ms"] for r in rows]),
        io_ms=np.concatenate([r["io_ms"] for r in rows]),
    )
    with open(str(stem) + ".csv", "w") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary))
        wr.writeheader()
        wr.writerow(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--size", type=int, choices=(1, 30), required=True)
    cli.add_argument("--probes", type=int, nargs="+", required=True)
    cli.add_argument("--n", type=int, default=1024)
    args = cli.parse_args()
    assert 0 < args.n <= 1024 and args.n % BATCH == 0
    bench = Benchmark(args.size, max(args.probes))
    for p in args.probes:
        if (OUT / f"{args.size}m.p{p}.n{args.n}.csv").exists():
            continue
        for start in (0, 4, 8, 12):
            bench.request(start, p)
        rows = []
        for start in range(0, args.n, BATCH):
            rows.append(bench.request(start, p))
            if start % 128 == 0:
                print("progress", args.size, p, start, flush=True)
        save(rows, args.size, p, args.n)
