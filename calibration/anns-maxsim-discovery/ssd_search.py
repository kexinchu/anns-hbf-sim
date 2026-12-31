"""Execute online MaxSim plans with phase-dependent direct reads of real SciFact vectors."""
import argparse
import ctypes
import hashlib
import json
import mmap
import os
import platform
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from paid_page_scores import PAGE, ROW, page_union
from scifact_oracle import HERE, ROOT, load_data
from split_page_probe import K, VERIFY, shortlist

MODES = ("feedback_256", "packed_cell_384", "direct_512")
DATA = ROOT / "build/anns-maxsim-discovery"
TEMP = DATA / "direct-read"
NATIVE = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags='C_CONTIGUOUS')


def now_ms():
    return time.perf_counter_ns() * 1e-6


class Index:
    def __init__(self, ref, prepare, with_doc):
        arrays, _, self.hashes = load_data(DATA)
        self.qs, self.ql, self.lens = arrays["queries"], arrays["query_lens"], arrays["doclens"]
        self.offsets = np.r_[0, np.cumsum(self.lens)]
        owner = np.repeat(np.arange(len(self.lens)), self.lens)
        with np.load(DATA / "ivf-256-spherical-v1.npz") as ix:
            cell, self.centers = ix["ids"], ix["centers"]
        nc = len(self.centers)
        self.counts = np.bincount(owner * nc + cell, minlength=len(self.lens) * nc).reshape(-1, nc)
        self.occupied = [np.flatnonzero(c) for c in self.counts]
        order = np.argsort(owner * nc + cell, kind="stable")
        self.cells = cell[order]
        votes = np.zeros_like(self.counts)
        for qid in ref["train_queries"]:
            *_, nominated, _ = self.route(qid)
            votes[np.arange(len(self.lens)), nominated] += 1
        self.popular = votes.argmax(axis=1)
        hot = self.cells == self.popular[owner]
        packed = np.r_[np.flatnonzero(hot), np.flatnonzero(~hot)]
        self.address = np.empty_like(packed)
        self.address[packed] = np.arange(len(packed))
        self.npages = (len(packed)*ROW + PAGE - 1)//PAGE
        self.files = {}
        self.image_hashes = {}
        self.addresses = {"packed": self.address}
        if with_doc:
            self.addresses["doc"] = np.arange(len(packed))
        for layout in self.addresses:
            raw = TEMP / (layout + ".f16")
            permutation = order[packed] if layout == "packed" else order
            if prepare or not raw.exists():
                with raw.open("wb") as f:
                    for batch in np.array_split(permutation, 32):
                        slab = arrays["documents"][batch]
                        assert slab.dtype == np.float16 and slab.shape[1] * 2 == ROW
                        f.write(slab.tobytes())
                    f.write(bytes(self.npages*PAGE - len(packed)*ROW))
                    f.flush()
                    os.fsync(f.fileno())
            assert raw.stat().st_size == self.npages * PAGE
            with raw.open("rb") as f:
                self.image_hashes[layout] = hashlib.file_digest(f, "sha256").hexdigest()
            self.files[layout] = os.open(raw, os.O_RDONLY | os.O_DIRECT)
        self.cache = mmap.mmap(-1, self.npages * PAGE)
        self.rows = np.ndarray((len(packed), ROW//2), dtype=np.float16, buffer=self.cache)
        self.ptr = self.rows.ctypes.data
        assert self.ptr % PAGE == 0
        self.lib = ctypes.CDLL(str(TEMP / "fetch.so"), use_errno=True)
        self.lib.read_runs.argtypes = [ctypes.c_int, ctypes.c_void_p, NATIVE, NATIVE, ctypes.c_int, ctypes.c_int]
        self.lib.read_runs.restype = ctypes.c_int

    def route(self, qid):
        return shortlist(self.qs[qid, :self.ql[qid]], self.centers, self.counts, self.occupied)

    def read(self, layout, new, workers):
        pages = np.flatnonzero(new)
        if not len(pages):
            return 0, 0
        breaks = np.flatnonzero(np.diff(pages) != 1)
        first = pages[np.r_[0, breaks + 1]]
        last = pages[np.r_[breaks, len(pages)-1]] + 1
        # Limit each pread to the host device's observed 128 KiB maximum.
        requests = (last-first+31)//32
        starts = np.repeat(first, requests) + 32*(np.arange(requests.sum()) -
                 np.repeat(np.cumsum(requests) - requests, requests))
        lengths = np.minimum(32, np.repeat(last, requests) - starts)
        err = self.lib.read_runs(self.files[layout], self.ptr, starts, lengths, len(starts), workers)
        if err:
            raise OSError(err, os.strerror(err))
        return len(first), len(starts)


def search(index, qid, mode, workers, layout):
    begin = now_ms()
    q = index.qs[qid, :index.ql[qid]]
    docs, original, desired, nominated, similarity = index.route(qid)
    route_ms = now_ms() - begin
    lens = index.lens[docs]
    local = np.repeat(np.arange(K), lens)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    ref = np.arange(len(local)) + (index.offsets[docs] - starts)[local]
    address, cell = index.addresses[layout][ref], index.cells[ref]
    a, b = address * ROW // PAGE, ((address + 1) * ROW - 1) // PAGE
    loaded = np.zeros(index.npages, bool)
    scored = np.zeros(len(local), bool)
    dots = np.full((len(q), len(local)), -np.inf, dtype=np.float32)
    counts, read_ms = {}, 0.

    def read(stage, requested, active):
        nonlocal read_ms
        wanted = page_union(a[requested], b[requested], index.npages)
        new = wanted & ~loaded
        begin_io = now_ms()
        runs, preads = index.read(layout, new, workers)
        read_ms += now_ms() - begin_io
        loaded[:] |= wanted
        ready = np.flatnonzero(active[local] & loaded[a] & loaded[b] & ~scored)
        for group in range(0, len(ready), 8192):
            sel = ready[group:group+8192]
            dots[:, sel] = q @ index.rows[address[sel]].astype(np.float32).T
        scored[ready] = True
        counts[stage] = [int(new.sum()), runs, preads, int(len(ready)*len(q))]

    rank = np.lexsort((docs, -original[docs]))
    width = int(mode.rsplit("_", 1)[1])
    if mode != "direct_512":
        pilot = index.popular if mode == "packed_cell_384" else nominated
        read("pilot", cell == pilot[docs[local]], np.ones(K, bool))
        missing = np.zeros((K, len(index.centers)), bool)
        missing[local[~scored], cell[~scored]] = True
        estimate = np.maximum.reduceat(dots, starts, axis=1).astype(np.float64)
        for d, mask in enumerate(missing):
            if mask.any():
                estimate[:,d] = np.maximum(estimate[:,d], similarity[:,mask].max(axis=1))
        rank = np.lexsort((docs, -estimate.sum(axis=0)))
    active = np.zeros(K, bool)
    active[rank[:width]] = True
    read("continuation", active[local] & desired[docs[local], cell], active)
    eligible = np.flatnonzero(active)
    partial = np.maximum.reduceat(dots, starts, axis=1)[:,eligible].sum(axis=0, dtype=np.float64)
    verify = eligible[np.lexsort((docs[eligible], -partial))[:VERIFY]]
    final = np.zeros(K, bool)
    final[verify] = True
    read("verify", final[local], final)
    exact = np.maximum.reduceat(dots, starts, axis=1)[:,verify].sum(axis=0, dtype=np.float64)
    top = docs[verify[np.lexsort((docs[verify], -exact))[:10]]]
    return dict(total_ms=now_ms()-begin, route_ms=route_ms, fetch_ms=read_ms,
                stages=counts, top10=top.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=24)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--compare-doc", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads((HERE / "pilot_placement.json").read_text())
    rng = np.random.default_rng(917221)
    pool = ref["confirmation96"]["trials"]
    selected = [pool[i] for i in rng.permutation(len(pool))[:args.queries]]
    plans = [("packed", mode) for mode in MODES]
    if args.compare_doc:
        plans.append(("doc", "direct_512"))
    with threadpool_limits(limits=2, user_api="blas"):
        index = Index(ref, args.prepare, args.compare_doc)
        assert index.hashes == ref["source_sha256"]
        warmup = ref['trials'][0]['query']
        for workers in [1, 8]:
            for layout, mode in plans:
                search(index, warmup, mode, workers, layout)
        trials = []
        for rep in range(args.reps):
            for i in rng.permutation(len(selected)):
                row = selected[i]
                for job in rng.permutation(len(plans)*2):
                    layout, mode = plans[job//2]
                    workers = (1,8)[job%2]
                    record = search(index, row["query"], mode, workers, layout)
                    old = row["arms"][layout + "/" + mode]
                    pages, runs, requests, dots = np.sum(list(record["stages"].values()), axis=0)
                    assert (pages, runs, dots, record["top10"]) == (
                        old["pages"], old["runs"], old["dots"], old["top10"])
                    trials.append(dict(q=row["query"], mode=mode, layout=layout, workers=workers, rep=rep,
                                       hits=old["hits"], **record))
                if len(trials) % 48 == 0:
                    print("verified executions", len(trials), flush=True)
    out = dict(source_sha256=index.hashes, image_sha256=index.image_hashes, kernel=platform.release(),
               page_bytes=PAGE, max_request_bytes=32*PAGE, selection_seed=917221,
               description="Live embedding-to-ID wall time on prebuilt/resident metadata and direct-I/O files. Preselected queries, randomized interleaved plans, query-local availability reset. BLAS=2. fetch_ms includes construction of contiguous runs, 128 KiB splits, and threaded direct preads. Within-condition repetitions share the drive and controller cache.",
               selected=[r["query"] for r in selected], trials=trials)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
