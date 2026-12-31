"""T226 offline checks only. Run from the repository root with Python 3.11+."""
import argparse
import csv
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E39 = ROOT / "experiments/E039_gpu-ftl-sg3"
OLD = E39 / "results/order-clock-001"
RAW = OLD / "raw/list_gemm"
INPUT = Path("/data/anns-hbf-e039-order/order-clock-001/list_gemm")
SHA_FEES = "c96e2125ea89bd6a7068a40f7af8e539a676fa1ae6dfb210657af9d49f4cf78d"
SHA_SQ = "83d1dc615d840f392de0bd18a8db08a2803270f4c93ab0947d469b863fbf49e0"
SHA_RANK = "d964f304ec00bd1ad4ffd456898a02a2070a327bdd847e1e21359f561e12358e"
T = 3_000_000_000_000
N = 11_559_448
GRAIN = 524_288
GOAL = 39_000
OLD_TICKS = (77_832_340_276, 77_862_574_700)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return [{k: int(v) for k, v in x.items()} for x in csv.DictReader(f)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, expected):
    assert sha(path) == expected, ("SHA256", path)
    return path


# Reuse only the pre-existing, separately reviewed bell and ACK verifier.
old_code = verified(E39 / "verification/ledger.py",
                    "724057202a62521b6cd9f15221548cfb96f5b1ce0728436c9955d650029a29d8")
spec = importlib.util.spec_from_file_location("frozen_wire", old_code)
wire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wire)


def proof_of_input(rep, fees, source):
    """Independently construct physical addresses, destination, width and slot epoch."""
    cmd = np.memmap(verified(source / f"commands{rep}.bin", SHA_SQ),
                    "<u4", "r").reshape(N, 4)
    with np.load(verified(E39 / "gpu/device-001/production.npz", SHA_RANK)) as arr:
        start, sizes, rank = (arr[k].astype(np.int64) for k in ("start", "sizes", "rank"))
    assert start.shape == sizes.shape == (223454,) and rank.shape == (32, 64, 224)
    assert not (start % 4).any() and (sizes >= 0).all()
    assert np.array_equal(start[1:], np.cumsum((sizes[:-1] + 3) // 4) * 4)
    heads = rank[rep * 16:(rep + 1) * 16]
    ids = np.concatenate((heads[:, :, :93], heads[:, :, :38] + 111727), axis=2)
    pairs = int(sizes[ids].sum())
    assert pairs == 49_491_635
    count = {k: np.zeros(k, dtype=np.int64) for k in (16, 256, 512, 1024, 2048)}
    offset = 0
    for b, batch in enumerate(ids):
        chosen = np.unique(batch)
        qty = (sizes[chosen] + 3) // 4
        n = int(qty.sum())
        assert GRAIN < n <= 2 * GRAIN
        assert [f["pages"] for f in fees[2*b:2*b+2]] == [GRAIN, n - GRAIN]
        pos = np.arange(n)
        pages = np.repeat(start[chosen] // 4 - (np.cumsum(qty) - qty), qty) + pos
        assert int(pages.min()) >= 0 and int(pages.max()) < 2**27
        assert np.all(np.diff(pages) > 0)
        # Modulo 16 is channel. The next four bits are die and bank.
        # The next three are physical plane. Key numbering can permute lanes.
        for k, hist in count.items():
            hist += np.bincount(pages % k, minlength=k)
        fields = [pages // 16 * 64, pos, 64 | (pages % 16), 2*b + 1 + pos // GRAIN]
        for col, expected in enumerate(fields):
            assert np.array_equal(cmd[offset:offset+n, col], expected), (rep, b, col)
        offset += n
    assert offset == N and count[2048].min() > 2
    return dict(records=N, pairs=pairs, sq_sha256=SHA_SQ,
                busiest={k: int(hist.max()) for k, hist in count.items()})


def clock(stats, groups, fees, rep):
    """Reconstruct elapsed ticks from all independently frozen fees and raw overlap."""
    assert len(groups) == len(fees) == 32
    slots = []
    stream = []
    batch_ticks = []
    parts = dict(front=0, pre=0, free=0, congestion=0, post=0, wait=0)
    for pos, (g, f) in enumerate(zip(groups, fees, strict=True)):
        b, slot = divmod(pos, 2)
        assert (g["batch"], g["group"], g["pages"]) == (b, slot, f["pages"])
        assert (f["rep"], f["batch"], f["group"]) == (rep, b, slot)
        assert g["admit"] == (0 if b < 2 else groups[2*b-3]["end"])
        assert g["admit"] <= g["front"] <= g["publish"] <= g["first"] <= g["last"]
        assert g["last"] < g["ready"] <= g["start"] <= g["core"] < g["done"] <= g["end"]
        assert 0 <= g["live"] <= stats["peak_qd"]
        assert g["slots"] == sum(x["first"] < g["end"] <= x["end"] for x in groups)
        assert g["last"] - g["first"] >= (g["pages"] - 1) * 3000
        assert g["ready"] - g["first"] >= g["pages"] * 4096
        if pos:
            assert g["first"] >= groups[pos-1]["last"] + 3000
        release = groups[pos-2]["end"] if pos >= 2 else 0
        assert g["first"] >= max(g["publish"], release) + f["publish_ticks"]
        slots += [(g["first"], 1), (g["end"], -1)]
        if slot:
            assert all(g[k] == groups[pos-1][k] for k in ("admit", "front", "publish"))
            assert f["front_ticks"] == 0 and g["start"] >= groups[pos-1]["end"]
            batch_ticks.append(g["end"] - g["admit"])
        else:
            assert g["publish"] - g["front"] == f["front_ticks"]
            stream.append((g["front"], g["publish"], 0))
        assert g["core"] - g["start"] == f["pre_ticks"]
        assert g["end"] - g["done"] == f["post_ticks"]
        lo, hi, overlap = f["free_ticks"], f["busy_ticks"], g["overlap"]
        penalty = Fraction((hi - lo) * overlap, hi)
        dt = g["done"] - g["core"]
        assert 0 <= overlap <= dt and 0 < lo <= dt <= hi + 1
        assert dt == lo + int(penalty + Fraction(1, 2))
        stream.append((g["start"], g["end"], g["wait"]))
        for k in ("front", "pre", "free", "post"):
            parts[k] += f[k + "_ticks"]
        parts["congestion"] += dt - lo
        parts["wait"] += g["wait"]
    active = 0
    for _, delta in sorted(slots):
        active += delta
        assert 0 <= active <= 2
    assert active == 0
    now = 0
    for start, end, gap in sorted(stream):
        assert start - now == gap >= 0
        now = end
    assert now == sum(parts.values()) == groups[-1]["end"] == stats["wall_ticks"]
    assert sum(g["overlap"] for g in groups) <= stats["rx_ticks"] <= now
    return dict(ticks=now, qps=1024*T/now, returned_TBps=N*4096*T/now/1e12,
                reaches_39000=1024*T >= GOAL*now, reaches_38000=1024*T >= 38000*now,
                headroom_ticks=1024*T//GOAL - now,
                mean_ms=sum(batch_ticks)*1000/(16*T), p99_ms=max(batch_ticks)*1000/T,
                meets_10ms=sum(batch_ticks)*1000 <= 10*16*T, parts=parts)


def inspect_window(path, rep, width, tr, fees, proof, *, baseline=False):
    m = read(path / "stats.json")
    assert (m["rep"], m["strict"], m["tr_us"], m["prefix"]) == (rep, width == 1, tr, 0)
    assert m["drained"] and m["gpu_sq"] and not m["live_bridge"]
    assert m["pages"] == m["delivered"] == m["cq_retired"] == N
    assert m["senses"] == N and m["cache_hits"] == 0
    assert m["link_busy_ps"] == 21_334*N and m["core_busy_ps"] == 32_000*N
    busiest = proof["busiest"]
    assert m["max_link_ps"] == 21_334 * busiest[16]
    assert m["rx_ticks"] == 4096*N
    assert 0 < m["peak_accepted"] <= m["peak_port"] <= 128
    assert 0 < m["peak_sink"] <= m["peak_qd"] <= 20_000 and m["peak_slots"] == 2
    assert 0 < m["peak_ingress"] <= 16 and 0 < m["peak_egress"] <= 8
    assert 0 < m["peak_arb"] <= 256*width
    groups = sorted(rows(path / "groups.csv"), key=lambda g: (g["batch"], g["group"]))
    time = clock(m, groups, fees, rep)
    assert m["bells"] == 45_163
    evidence = wire.check_wire(path, m, groups, fees)
    lower = max(m["max_link_ps"], busiest[256*width]*(tr*1_000_000+(34_000 if baseline else 0)))
    assert time["ticks"] >= 3*lower
    return dict(rep=rep, **time, wire=evidence, peak_arb=m["peak_arb"],
                busiest_resource_min_ticks=3*lower)


def paired(windows):
    assert [w["rep"] for w in windows] == [0, 1]
    return dict(pooled_qps=2048*T/sum(w["ticks"] for w in windows),
                both_39000=all(w["reaches_39000"] for w in windows),
                both_10ms=all(w["meets_10ms"] for w in windows), windows=windows)


def baseline():
    manifest = verified(OLD / "run.json",
                        "3d9fb792353f091f38c2d8209ba0f74e57ff8ca41c1b3cf3571367b7ac4f9fe3")
    meta = read(manifest)
    assert meta["exit_code"] == 0 and meta["status"] == "completed"
    for file, expected in meta["raw_sha256"].items():
        verified(ROOT / file, expected)
    score = read(verified(E39 / "verification/score-004.json",
                          "43848576d9547f949b0614d28e6b38f1a2876e0738c75d2ce76be36039271afe"))
    verified(E39 / "results/score-004/run.json", score["manifest_sha256"])
    assert score["hits"] == [9742, 9742] and score["peak_standalone_job_bytes"] <= 7*2**30
    fees = rows(verified(RAW / "fees.csv", SHA_FEES))
    verified(INPUT / "fees.csv", SHA_FEES)
    assert len(fees) == 64
    proofs, windows = [], []
    for rep in (0, 1):
        name = "r" + str(rep)
        receipt = read(RAW / name / "receipt.json")
        assert receipt["returncode"] == 0 and receipt["started"] < receipt["finished"]
        assert receipt["command"][1:] == ["--gpu-sq", str(INPUT), str(rep), "2", "0", str(INPUT/name)]
        for file in ("ack.u32", "bells.csv", "groups.csv", "stats.json"):
            path = INPUT / name / file
            verified(path, receipt["outputs"][str(path)])
            if file in ("groups.csv", "stats.json"):
                verified(RAW / name / file, sha(path))
        costs = fees[32*rep:32*rep+32]
        proof = proof_of_input(rep, costs, INPUT)
        proofs.append(proof)
        w = inspect_window(INPUT / name, rep, 8, 2, costs, proof, baseline=True)
        assert w["ticks"] == OLD_TICKS[rep]
        windows.append(w)
    return dict(fees_sha256=SHA_FEES, rank_sha256=SHA_RANK,
                archived_hits=score["hits"], input=proofs, **paired(windows)), fees


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    old, _ = baseline()
    print(json.dumps(old, indent=2))
