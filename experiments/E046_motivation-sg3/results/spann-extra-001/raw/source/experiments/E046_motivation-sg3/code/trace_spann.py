"""Recover B4 SPANN postings, quality and application timing from the staged series."""
import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path("build/tier30/spann")
BASE = Path("experiments/laion-ivf-rabitq/tier-frontier")
FIG = BASE / "figure/30m-recall-qps.csv"
Q = Path("build/laion-ivf/graph-v1/query.npy")
GT = Path("build/laion-ivf/scale/data/30m.gt.npy")
B = 4
N = 1024
NB = N // B
K = 10


def digest(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def extract(p, src, gt, pages_by_head, records_by_head, ids, sources):
    with np.load(src) as f:
        raw = dict(f)
    data = raw["data"]
    assert data.shape == (2 * NB, 10)
    assert list(raw["columns"]) == [
        "rep", "query_index", "hits", "route_ms", "score_ms", "wait_ms",
        "physical_pages", "rounds", "posting_lists", "rows_scored",
    ]
    np.testing.assert_array_equal(data[:, 0], np.repeat([0, 1], NB))
    np.testing.assert_array_equal(data[:, 1], np.tile(np.arange(0, N, B), 2))
    answers = raw["answers"].reshape(2 * NB, B, K)
    assert (answers >= 0).all() and (answers < 30_000_000).all()
    assert (np.diff(np.sort(answers, axis=-1), axis=-1) > 0).all()
    hits = (answers[..., None] == np.tile(gt, (2, 1)).reshape(-1, B, 1, K)).any(2)
    np.testing.assert_array_equal(hits.sum((1, 2)), data[:, 2])
    ranks = raw["selected_heads"].reshape(2 * NB, B, -1)[:, :, :p]
    active = raw["active"].reshape(2 * NB, B, p)
    np.testing.assert_array_equal(active.sum((1, 2)), data[:, 8])
    assert np.all(data[:, 7] == 1)
    lists = raw["page_lists"]
    offsets = raw["offsets"]
    assert offsets[0] == 0 and offsets[-1] == len(lists)
    # Cache counts only within a setting, never change the recorded page stream.
    unique = {}
    def unique_ids(heads):
        key = heads.tobytes()
        if key not in unique:
            rec = [ids[records_by_head[h]:records_by_head[h + 1]] for h in heads]
            if not rec:
                return 0
            ordered = np.concatenate(rec)
            ordered.sort()
            unique[key] = 1 + np.count_nonzero(ordered[1:] != ordered[:-1])
        return unique[key]

    for rep in (0, 1):
        sl = slice(rep * NB, (rep + 1) * NB)
        t = data[sl]
        cuts = np.r_[0, np.cumsum(t[:, 6].astype("<i8"))]
        pages = np.empty(cuts[-1], dtype="<u4")
        useful = np.zeros(NB, "<f8")
        query_unique = np.zeros(NB, "<f8")
        scored = np.zeros(NB, "<f8")
        for batch in range(NB):
            i = rep * NB + batch
            heads = lists[offsets[i]:offsets[i+1]]
            selected = ranks[i][active[i]]
            assert np.array_equal(np.unique(selected), heads)
            scored[batch] = (records_by_head[selected+1] - records_by_head[selected]).sum() * 1024
            assert scored[batch] == t[batch, 9] * 1024
            useful[batch] = 1024 * unique_ids(heads)
            query_unique[batch] = 1024 * sum(unique_ids(r[a]) for r, a in zip(ranks[i], active[i]))
            assert useful[batch] <= query_unique[batch] <= scored[batch]
            # Match spann30_media.cpp. Issue each page of each nonempty
            # selected list once, sorted by physical page number per B4 batch.
            head_pages = pages_by_head[heads]
            length = pages_by_head[heads+1] - head_pages
            assert length.sum() == cuts[batch+1] - cuts[batch] and np.all(length > 0)
            out = pages[cuts[batch]:cuts[batch+1]]
            out[:] = np.arange(len(out), dtype="<u4")
            start = np.cumsum(length, dtype="<i8") - length
            out += np.repeat((head_pages - start).astype("<u4"), length)
            assert np.all(out[1:] > out[:-1])
            assert np.array_equal(out[start], head_pages)
            assert np.array_equal(out[start + length - 1] + 1, head_pages + length)
        assert np.all(useful <= np.diff(cuts) * 4096)
        yield dict(method="spann", config=f"lists={p}", repeat=rep, recall=hits[sl].mean(),
                   pages=pages, cuts=cuts, batch=np.arange(NB, dtype="<i4"),
                   base_us=(t[:, 3] + t[:, 4]) * 1000, overlap_us=np.zeros(NB, "<f8"),
                   route_us=t[:, 3] * 1000, score_us=t[:, 4] * 1000,
                   useful_bytes=useful, query_unique_bytes=query_unique, scored_bytes=scored,
                   sources_sha256=json.dumps(sources, sort_keys=True))


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    q = np.load(Q, mmap_mode="r")[:N]
    gt = np.load(GT, mmap_mode="r")[256:1280]
    assert q.shape == (N, 512) and gt.shape == (N, K)
    qsha, gsha = [sha256(a.tobytes()).hexdigest() for a in (q, gt)]
    assert qsha == "cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b"
    assert gsha == "e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16"
    with np.load(ROOT / "directory.npz") as d:
        pages, records, counts = d["offsets"], d["record_offsets"], d["counts"]
    ids = np.memmap(ROOT / "posting_ids.i32", "<i4", "r")
    assert records[0] == pages[0] == 0 and records[-1] == len(ids) == 82_527_928
    np.testing.assert_array_equal(np.diff(records), counts)
    np.testing.assert_array_equal(np.diff(pages), (counts.astype("<i8") * 1028 + 4095) // 4096)
    frontier = ROOT / "staged/frontier.csv"
    sources = {str(x): digest(x) for x in (ROOT / "directory.npz", ROOT / "posting_ids.i32",
               FIG, frontier, BASE / "spann30_query.py", BASE / "spann30_staged.py",
               BASE / "spann30_query.cu", BASE / "spann30_media.cpp")}
    sources.update(query_1024_c_order=qsha, gt_256_to_1279_c_order=gsha)
    with FIG.open() as f:
        fig = {r["setting"]: r for r in csv.DictReader(f) if r["method"].startswith("SPANN")}
    with frontier.open() as f:
        rows = {r["setting"]: r for r in csv.DictReader(f)}
    assert len(rows) == 18 and fig.keys() == rows.keys()
    total = rounds = 0
    for setting, row in sorted(rows.items(), key=lambda kv: abs(int(kv[0].split("=")[1]) - 35)):
        p = int(setting.split("=")[1])
        src = ROOT / f"staged/p{p}.npz"
        assert fig[setting]["variant"] == "serial, prestaged payloads"
        assert float(row["peak_gib"]) <= 7 and int(row["queries"]) == N and int(row["repeat"]) == 2
        archive = {**sources, str(src): digest(src)}
        n = hits = fee = 0
        for trace in extract(p, src, gt, pages, records, ids, archive):
            hits += trace["recall"]
            n += len(trace["pages"])
            rounds += len(trace["batch"])
            fee += trace["base_us"].sum()
            name = f"spann_p{p:03d}_r{trace['repeat']}.npz"
            with (dest / name).open("xb") as out:
                np.savez(out, **trace)
        for y in (row, fig[setting]):
            np.testing.assert_allclose([hits/2, n/(N*2), fee/(2*NB*1000)],
                                       [float(y[k]) for k in ("recall", "pages_q", "gpu_ms")],
                                       rtol=0, atol=1e-12)
        print(setting, n, "pages", hits / 2, "recall", flush=True)
        total += n
    assert total == 391_814_692 and rounds == 9_216
    print(f"SPANN {len(rows)} settings, {2*len(rows)} traces, {total} pages, {rounds} rounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
