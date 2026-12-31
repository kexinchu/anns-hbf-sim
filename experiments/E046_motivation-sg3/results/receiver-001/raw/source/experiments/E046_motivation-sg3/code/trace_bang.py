"""Rebuild the screenshot BANG waves and retained application time (E046/T164).

Run at the project root with one argument, an output directory. Columns and
the timing decomposition follow tier-frontier/graph30/{analyze,timeline}.py.
The host-file page fixture and all earlier HBF service times are excluded.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np


GRAPH = Path("build/tier30/graph")
DATA = Path("build/laion-ivf")
FIG = Path("experiments/laion-ivf-rabitq/tier-frontier/figure/30m-recall-qps-paired.csv")
BATCHES, LANES, RECORDS, N = 256, 4, 3, 30_000_000
QUERIES = BATCHES * LANES


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def required(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def extract(path, setting, gt, sources):
    """Recover exact cold pages, in batch, dependency-wave, page order."""
    def load(suffix):
        f = required(Path(str(path) + "." + suffix))
        sources[str(f)] = digest(f)
        return f

    load("ok")
    spans = np.fromfile(load("spans"), dtype="<i8").reshape(BATCHES, 2)
    cuts = np.fromfile(load("cuts"), dtype="<i8").reshape(-1, 7)
    ids = np.fromfile(load("ids"), dtype="<u8").reshape(QUERIES, 10)
    info = json.loads(load("summary.json").read_text())
    assert info["setting"] == setting and info["queries"] == QUERIES
    assert info["batch"] == LANES and info["inflight_batches"] == 1
    assert info["observed_gpu_used_bytes"] <= 7 * (1 << 30)
    assert info["gt_sha256"] == sha256(gt.tobytes()).hexdigest()
    assert info["exact_fp64_max_excess"] == 0
    assert np.all(ids < N) and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    hits = (ids[:, :, None] == gt[:, None, :]).any(1).sum(1)
    recall = hits.sum() / (QUERIES * 10)
    assert recall == info["recall"]

    ready, sort_end, resume = cuts[:, :3].T
    assert np.all(ready <= sort_end) and np.all(sort_end <= resume)
    assert np.all(resume[:-1] <= ready[1:])
    assert np.all(spans[:, 0] < spans[:, 1]) and np.all(spans[:-1, 1] <= spans[1:, 0])
    wave_batch = np.searchsorted(spans[:, 1], ready, side="right")
    np.testing.assert_array_equal(np.unique(wave_batch), np.arange(BATCHES))
    assert np.all(ready >= spans[wave_batch, 0]) and np.all(resume <= spans[wave_batch, 1])
    # Match the original packed_trace publication order. Coalesce within
    # each wave and suppress pages already served in the current B4 batch.
    nodes = cuts[:, 3:]
    assert np.all((nodes == -1) | ((nodes >= 0) & (nodes < N)))
    wave_pages = np.sort(nodes // RECORDS, axis=1)
    key = wave_batch[:, None] * (N // RECORDS) + wave_pages
    key[wave_pages < 0] = -1
    _, first = np.unique(key.ravel(), return_index=True)
    keep = np.zeros_like(wave_pages, dtype=bool)
    keep.ravel()[first] = True
    keep &= wave_pages >= 0
    pages = wave_pages[keep].astype("<u4")
    counts = keep.sum(axis=1)
    send = counts > 0
    batch = wave_batch[send].astype("<i4")
    offsets = np.r_[0, np.cumsum(counts[send], dtype="<i8")]
    assert offsets[-1] == len(pages)
    assert np.all((np.diff(offsets) > 0) & (np.diff(offsets) <= LANES))

    # Only [ready, sort_end) can hide a read. Leave the sort in base when
    # no new pages are required. Avoid charging the fixture, even on hits.
    def by_batch(values):
        return np.bincount(wave_batch, weights=values, minlength=BATCHES)
    fixture_ns = by_batch(resume - sort_end)
    application_ns = spans[:, 1] - spans[:, 0] - fixture_ns
    sort_ns = sort_end - ready
    base_us = (application_ns - by_batch(sort_ns * send)) / 1e3
    overlap_us = sort_ns[send] / 1e3
    assert np.all(base_us > 0) and np.all(overlap_us >= 0)
    with np.load(load("summary.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["answers"], ids)
        np.testing.assert_array_equal(archive["hits"], hits)
        np.testing.assert_array_equal(archive["pages_batch"], by_batch(counts))
        np.testing.assert_array_equal(archive["ready"], counts[send])
        np.testing.assert_array_equal(archive["cold_rounds"], np.bincount(batch))
        np.testing.assert_array_equal(archive["rounds"], by_batch((nodes >= 0).any(1)))
        np.testing.assert_allclose(archive["fixture_ms"], fixture_ns / 1e6, rtol=0, atol=1e-10)
        np.testing.assert_allclose(archive["gpu_sw_ms"] * 1e3,
                                   base_us + np.bincount(batch, weights=overlap_us),
                                   rtol=0, atol=1e-8)

    return dict(method="bang", config=setting, repeat=info["repeat"], recall=recall,
                pages=pages, cuts=offsets, batch=batch, base_us=base_us,
                overlap_us=overlap_us, useful_bytes=np.zeros(BATCHES, dtype="<f8"))


def device_sensitivity(dest, gt, fixed):
    """Independent CUPTI activity pass for both L=76 widths. No host spans."""
    graph_code = FIG.parents[1] / "graph"
    sys.path.insert(0, str(graph_code.resolve()))
    # Only the repository's parser and stage decomposition are needed.
    # Never call its legacy HBF model (simulate).
    from replay import kernels, stages, INVALID

    for width in (128, 224):
        prefix = "test224" if width == 224 else "test"
        sources = fixed.copy()
        for code in (graph_code / "replay.py", FIG.parents[2] / "scale256/stream30/media.py"):
            sources[str(code)] = digest(code)

        def source(suffix):
            f = required(GRAPH / f"{prefix}.L76.r0.m1.{suffix}")
            sources[str(f)] = digest(f)
            return f

        source("ok")
        peak = int(re.search(r"device_used_bytes (\d+)", source("log").read_text()).group(1))
        assert peak <= (7 << 30)
        info = json.loads(source("device.json").read_text())
        assert (info["L"], info["pq_bytes"], info["queries"]) == (76, width, QUERIES)
        ids = np.fromfile(source("ids"), dtype="<u8").reshape(QUERIES, 10)
        assert np.all(ids < N) and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        recall = (ids[:, :, None] == gt[:, None, :]).any(1).sum() / (10 * QUERIES)
        assert recall == info["recall"]
        records = np.fromfile(source("parents"), dtype="<u4")
        events = kernels(source("kernels"), QUERIES)
        pages, cuts, batch, overlap_us = [], [0], [], []
        base_us = np.zeros(BATCHES)
        pos = 0
        for b, activity in enumerate(events):
            count = int(records[pos])
            assert count > 1
            nodes = records[pos + 1:pos + 1 + LANES * count].reshape(count, LANES)
            pos += 1 + LANES * count
            assert np.all((nodes == INVALID) | (nodes < N))
            work, published, required_pages = stages(activity, nodes)
            assert len(work) == 2 * count + 1 and work[0] == 0
            seen = set()
            base_us[b] = (sum(work[1::2]) + work[-1]) * 1e3
            for i in range(count):
                # Seed is a cold, non-overlapped read. Later iterations
                # publish immediately before the independent sort/merge.
                needed = required_pages[2 * i]
                if i:
                    np.testing.assert_array_equal(needed, published[2 * i - 1])
                new = [int(p) for p in needed if p not in seen]
                sort_us = work[2 * i] * 1e3
                if not new:
                    base_us[b] += sort_us
                    continue
                seen.update(new)
                pages.extend(new)
                cuts.append(len(pages))
                batch.append(b)
                overlap_us.append(sort_us)
            assert len(seen) == len(np.unique(nodes[nodes != INVALID] // RECORDS))
        assert pos == len(records) and len(pages) == info["pages_q"] * QUERIES
        np.testing.assert_allclose((base_us.sum() + sum(overlap_us)) / (BATCHES * 1000),
                                   info["gpu_device_ms"], atol=1e-11, rtol=0)
        with (dest / f"bang_cupti_pq{width}_l076_r0.npz").open("xb") as f:
            np.savez(f, method="bang", config=f"PQ{width},L=76,CUPTI", repeat=0,
                     recall=recall, pages=np.asarray(pages, "<u4"), cuts=np.asarray(cuts, "<i8"),
                     batch=np.asarray(batch, "<i4"), base_us=base_us,
                     overlap_us=np.asarray(overlap_us, "<f8"), useful_bytes=np.zeros(BATCHES),
                     sources_sha256=json.dumps(sources, sort_keys=True))
        print(f"BANG CUPTI PQ{width}, L=76: {recall=}, {len(pages)} pages, "
              f"{len(batch)} cold rounds, {info['gpu_device_ms']} device ms/batch")


def main(dest, cupti):
    dest.mkdir(parents=True, exist_ok=True)
    query = GRAPH / "test.queries"
    q = np.load(DATA / "graph-v1/query.npy", mmap_mode="r")[:QUERIES]
    assert q.shape == (QUERIES, 512) and q.dtype == np.float32
    assert query.read_bytes() == np.asarray(q.shape, "<u4").tobytes() + q.tobytes()
    gt = np.load(DATA / "scale/data/30m.gt.npy", mmap_mode="r")[256:1280]
    assert gt.shape == (QUERIES, 10)
    fixed = {str(s): digest(s) for s in (FIG, query, GRAPH / "frontier.csv")}
    fixed["query_1024_c_order"] = sha256(q.tobytes()).hexdigest()
    fixed["gt_256_to_1279_c_order"] = sha256(gt.tobytes()).hexdigest()
    if cupti:
        return device_sensitivity(dest, gt, fixed)
    with FIG.open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"].startswith("BANG")]
    with (GRAPH / "frontier.csv").open() as f:
        frontier = {r["setting"]: r for r in csv.DictReader(f)}
    assert len(rows) == len(frontier) == 30
    assert {r["setting"] for r in rows} == set(frontier)
    pages = rounds = 0
    for row in rows:
        setting = row["setting"]
        width, depth = re.fullmatch(r"PQ(128|224),L=(\d+)", setting).groups()
        prefix = "test224" if width == "224" else "test"
        reps = [int(k) for k in frontier[setting]["included_repetitions"].split()]
        assert reps == [3, 4] and int(row["repeat"]) == 2
        bundles = []
        for rep in reps:
            path = GRAPH / f"{prefix}.L{depth}.r{rep}.m2"
            sources = fixed.copy()
            trace = extract(path, setting, gt, sources)
            assert trace["repeat"] == rep
            trace["sources_sha256"] = json.dumps(sources, sort_keys=True)
            bundles.append(trace)
        n_pages = sum(len(t["pages"]) for t in bundles)
        n_rounds = sum(len(t["batch"]) for t in bundles)
        assert n_pages / (QUERIES * 2) == float(row["pages_q"])
        assert n_rounds / (BATCHES * 2) == float(row["new_page_rounds"])
        np.testing.assert_allclose(np.mean([t["recall"] for t in bundles]),
                                   float(row["recall"]), atol=1e-14, rtol=0)
        alg_us = sum(t["base_us"].sum() + t["overlap_us"].sum() for t in bundles)
        np.testing.assert_allclose(alg_us / (BATCHES * 2 * 1000), float(row["gpu_ms"]),
                                   atol=1e-12, rtol=0)
        for t in bundles:
            name = f"bang_pq{width}_l{int(depth):03d}_r{t['repeat']}.npz"
            with (dest / name).open("xb") as f:
                np.savez(f, **t)
        pages += n_pages
        rounds += n_rounds
    print(f"BANG {len(rows)} settings, {2 * len(rows)} traces, {pages} pages, {rounds} cold rounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cupti", action="store_true", help="Only emit the two independent L=76 CUPTI traces")
    args = parser.parse_args()
    main(args.dest, args.cupti)
