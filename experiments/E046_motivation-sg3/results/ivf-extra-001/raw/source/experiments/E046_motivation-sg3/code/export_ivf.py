"""E046 T165. Verify new GPU gap measurements, export only probe settings of interest."""
from pathlib import Path
import sys
import csv
import json
import numpy as np

from trace_ivf import check_truth, digest, file_sha, hits, emit, old_group_ticks, TIER


def export_ivf(src, out, truth):
    with (src / "ivf.csv").open() as f:
        table = {(int(r["nprobe"]), int(r["width"])): r for r in csv.DictReader(f)}
    for p in (220, 275, 350, 420, 600):
        for method, width in (("ivf", 256), ("fusion", 32)):
            ref = table[p, width]
            path = src / f"30m.p{p}.w{width}.n1024.npz"
            f = np.load(path)
            assert f["repeat"] == 2 and f["peak_gib"] <= 7 and f["duplicates"] == 0
            ans, ids, stop = f["answers"], f["candidates"], f["scanned"]
            assert ans.shape == (2048, 10) and ids.shape == (2048, 256)
            assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            assert np.all((ans[:, :, None] == ids[:, None, :]).any(axis=2))
            assert np.all(stop == (256 if width == 256 else 96))
            pages, offsets, sw = f["pages"], f["offsets"], f["gpu_sw_ms"]
            lengths = np.diff(offsets).reshape(sw.shape)
            assert np.all(lengths[:, -1] == 0) and np.all(lengths[:, :-1] > 0)
            assert float(ref["pages_per_query"]) == len(pages)/2048
            assert abs(float(ref["gpu_sw_ms"]) - sw.sum(axis=1).mean()) < 1e-10
            correct = hits(ans, np.tile(truth, (2, 1)))
            assert abs(correct.mean()/10 - f["recall"]) < 1e-12
            cuts = np.r_[0, np.cumsum(lengths[:, :-1].ravel())]
            nr = lengths.shape[1] - 1
            cold_hashes, used = [], []
            for i, block in enumerate(ids.reshape(512, 4, 256)):
                a = i * nr
                cold = pages[cuts[a]:cuts[a+1]]
                assert np.all(cold >= 7_500_000 + 6_500_000 // 8) and np.all(np.diff(cold) > 0)
                cold_hashes.append(digest(cold))
                seen = np.empty(0, "i8")
                for j in range(1, nr):
                    expected = np.unique(block[:, width*(j-1):width*j]//4)
                    fresh = np.setdiff1d(expected, seen, assume_unique=True)
                    assert np.array_equal(pages[cuts[a+j]:cuts[a+j+1]], fresh)
                    seen = np.concatenate((seen, fresh))
                used.append(np.unique(block[:, :int(stop[i*4])]).size*1024)
            if width == 256:
                all_cold, all_ids = cold_hashes, ids
            else:
                assert cold_hashes == all_cold and np.array_equal(ids, all_ids)
            for rep in (0, 1):
                b = 256 * rep
                r = rep + (2 if p == 350 else 0)
                sub = cuts[b*nr:(b+256)*nr+1]
                app_us = sw[b:b+256]*1000
                emit(out, f"{method}_p{p}_r{r}", method, p, correct[b*4:(b+256)*4].mean()/10,
                     pages[sub[0]:sub[-1]], sub - sub[0], np.repeat(np.arange(256), nr),
                     app_us.sum(axis=1), np.zeros(256*nr), np.zeros(256), path, repeat=r,
                     stage_us=app_us, useful_raw_bytes=np.array(used[b:b+256], "f8"),
                     candidates_sha256=digest(ids[b*4:(b+256)*4]))
    names = [TIER / "ivf_frontier.py", TIER.parent / "scale256/spill.py",
             TIER.parent / "scale/bench.py", TIER.parent / "scale256/refine.cu"]
    (out.parent / "ivf-files.json").write_text(json.dumps({str(x): file_sha(x) for x in names}, indent=2))


def export_rummy(src, out, truth):
    for p in (200, 260, 300, 365):
        run = src / f"30m.p{p}.n1024.npz"
        arch = np.load(run)
        tab, offsets = arch["batches"], arch["group_offsets"]
        pre, post = arch["pre_ms"] * 1000, arch["post_ms"] * 1000
        comp, old_ms = arch["compute_ms"] * 1000, arch["io_ms"]
        old_ticks = np.rint(old_ms * 3e6).astype("i8")
        correct = hits(arch["answers"], truth)
        assert np.array_equal(correct.reshape(-1, 4).sum(axis=1), tab[:, 6])
        assert np.all(tab[:, 8] == np.diff(offsets))
        assert np.array_equal(np.arange(256), tab[:, 0])
        info = src / f"probed_p{p}.npz"
        meta = np.load(info)
        cols, rows = meta["meta"], meta["offsets"]
        starts, lens = meta["starts"], meta["lens"]
        assert np.all(cols[:, 0] % 4 == 0)
        assert np.array_equal(np.diff(rows), tab[:, 9])
        ids = np.searchsorted(starts, cols[:, 0]//4)
        assert np.array_equal(starts[ids] * 4, cols[:, 0]) and np.array_equal(lens[ids], cols[:, 1])
        pages = np.empty(int(tab[:, 4].sum()), "u4")
        cuts = [0]
        batch = np.repeat(np.arange(256), np.diff(offsets))
        base = pre + post + comp[offsets[1:] - 1]
        overlap = np.roll(comp, 1)
        overlap[offsets[:-1]] = 0
        useful = []
        for b, row in enumerate(tab):
            m = cols[rows[b]:rows[b+1]]
            n = (m[:, 1] + 3)//4
            masks = ((m[:, 2, None] & (1 << np.arange(4))) != 0)
            assert np.all(masks.sum(axis=0) == p)
            assert n.sum() == row[4]
            assert np.dot(n, masks.sum(axis=1)) == row[5]
            assert np.all(np.diff(m[:, 0]) > 0)
            useful.append(int(m[:, 1].sum())*1024)
            ends = np.r_[0, np.cumsum(n)]
            lo = 0
            a, z = offsets[b:b+2]
            assert a == len(cuts) - 1
            while lo < len(m):
                hi = int(np.searchsorted(ends, ends[lo]+8192, side="right")-1)
                assert hi > lo
                begin = cur = cuts[-1]
                for (first, _, _, slot), count in zip(m[lo:hi], n[lo:hi]):
                    assert slot == 4*(cur - begin)
                    pages[cur:cur+count] = np.arange(first//4, first//4 + count, dtype="u4")
                    cur += int(count)
                assert old_group_ticks(pages[begin:cur]) == old_ticks[len(cuts)-1]
                cuts.append(cur)
                lo = hi
            assert z == len(cuts) - 1
            service = base[b] + np.maximum(old_ms[a:z]*1000, overlap[a:z]).sum()
            assert abs(service - 1000 * row[3]) < 1e-6
        with run.with_suffix(".csv").open() as f:
            ref, = csv.DictReader(f)
        assert float(ref["peak_gib"]) <= 7
        assert len(pages) == 1024 * float(ref["pages_per_query"])
        assert abs(correct.mean()/10 - float(ref["recall"])) < 1e-10
        emit(out, f"rummy_p{p}", "rummy", p, correct.mean()/10, pages,
             cuts, batch, base, overlap, useful, run, pre_us=pre, post_us=post,
             compute_us=comp, group_offsets=offsets, meta_sha256=file_sha(info), repeat=0)
        del pages


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    _, truth = check_truth()
    target, part, source = sys.argv[1:]
    out = Path(target) / "traces"
    out.mkdir(parents=True, exist_ok=False)
    src = root / "results" / source
    assert json.loads((src / "run.json").read_text())["status"] == "completed"
    if part == "ivf":
        export_ivf(src / "raw/ivf", out, truth)
    elif part == "rummy":
        export_rummy(src / "raw", out, truth)
    else:
        raise ValueError(part)
