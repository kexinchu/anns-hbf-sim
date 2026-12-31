"""T052, CPU only. Join B64 refs-001 with the active p35 lists and physical pages.

Output stems refer to the original E016 trace row. query[j] is the owner of
the j-th logical record, whose physical batch-local slot is pos[j]. Each bit
of owners[slot] represents a distinct query, including bit 63.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REF = EXP.parent / "E019_continuous-feed/results/refs-001/raw"
sys.path.insert(0, str(EXP.parent / "E018_streaming-slots/code"))
import work

check = work.check
BITS = np.left_shift(np.uint64(1), np.arange(64, dtype="<u8"))


def pack(pos, ends, active, pages):
    """Aggregate a bit per owning query, then a bit per requested physical lane."""
    per_query = active.sum(1)
    check(len(active) == 64 and per_query.min() > 0 and per_query.sum() == len(ends),
          "missing or inconsistent active lists")
    lengths = np.diff(ends, prepend=np.int32(0))
    check(lengths.min() > 0 and ends[-1] == len(pos) and 0 <= pos.min() <= pos.max() < 4*pages,
          "invalid list boundaries or local slot")
    query = np.repeat(np.repeat(np.arange(64, dtype="u1"), per_query), lengths)
    owners = np.zeros(4*pages, "<u8")
    # Indexed |= does not accumulate repeated indices. ufunc.at does.
    np.bitwise_or.at(owners, pos, BITS[query])
    bits = (owners != 0).reshape(-1, 4).astype("u1")
    mask = bits[:, 0] | (bits[:, 1] << 1) | (bits[:, 2] << 2) | (bits[:, 3] << 3)
    pairs = np.bitwise_count(owners).reshape(-1, 4).sum(axis=1, dtype="<i4")
    check(mask.min() > 0 and mask.max() <= 15, "unreferenced physical page")
    return mask, pairs, owners, query


def audit_batch(batch, pg, pos, ends, count, active, ranks, ans, gt, heads, ordered, slot):
    n = batch["n"]
    selected = ranks[active]
    check(len(pg) == n and (np.diff(pg) > 0).all() and sha256(pg).hexdigest() == batch["page_sha256"],
          "page trace changed")
    check(sha256(count).hexdigest() == batch["count_sha256"] and len(pos) == batch["records"]
          and len(ends) == batch["lists"] and np.array_equal(np.bincount(pos >> 2, minlength=n), count),
          "reference counts changed")
    lists = [ordered[int(h)] for h in selected]
    check(np.array_equal(np.cumsum([len(x) for x in lists]), ends), "list lengths changed")
    physical = (pg[pos >> 2] << 2) | (pos & 3)
    check(np.array_equal(physical, np.concatenate(lists)), "wrong physical slot, lane or posting order")
    mask, pairs, owners, query = pack(pos, ends, active, n)
    distinct = int(np.count_nonzero(owners))
    check(distinct == batch["distinct"] == np.bitwise_count(mask).sum() and np.all(pairs <= count),
          "distinct or pair accounting mismatch")
    # Independent check: sort each query's physical slots, remove duplicates
    # and count per page without relying on a population count of owner bits.
    boundaries = np.r_[0, ends[active.sum(1).cumsum()-1]]
    samples = []
    coverage = 0
    for q, (a, z) in enumerate(zip(boundaries, boundaries[1:])):
        x = np.sort(pos[a:z])
        unique = x[np.r_[True, x[1:] != x[:-1]]]
        check((query[a:z] == q).all() and ((owners[unique] & BITS[q]) != 0).all(),
              "missing query owner")
        samples.append(unique >> 2)
        # Compare original posting slots, independently of the compact owner table.
        requested = slot[np.concatenate((ans[q], gt[q]))]
        keys = (pg[unique >> 2] << 2) | (unique & 3)
        at = keys.searchsorted(requested).clip(max=len(keys)-1)
        found = (keys[at] == requested) | np.isin(requested, slot[heads[ranks[q, :10]]])
        check(found[:10].all(), "archived winner absent from this query's lists and scored heads")
        coverage += int(found[10:].sum())
    check(np.array_equal(np.bincount(np.concatenate(samples), minlength=n), pairs),
          "owner pairs differ from per-query de-duplication")
    hits = int((ans[:, :, None] == gt[:, None, :]).any(-1).sum())
    check((np.diff(np.sort(ans, axis=1), axis=1) > 0).all() and batch["hits"] == hits <= coverage,
          "ground truth or ordered IDs changed")
    stats = dict(batch, pairs=int(pairs.sum()), duplicates=len(pos)-int(pairs.sum()),
                 shared_vectors=int((np.bitwise_count(owners) > 1).sum()), gt_covered=coverage,
                 max_pairs=int(pairs.max()), mask_hist=np.bincount(mask, minlength=16).tolist())
    return stats, {"mask.u8": mask, "pairs.i32": pairs, "owners.u64": owners, "query.u8": query}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    check(not any(p for p in out.iterdir() if p.suffix in (".u8", ".i32", ".u64") or p.name == "summary.json"),
          "use a fresh output directory")
    run = json.loads((REF.parent / "run.json").read_text())
    check(run["status"] == "completed" and run["exit_code"] == 0, "incomplete refs run")
    manifest = {}
    work.check_hash(REF / "summary.json", manifest, run["raw_sha256"])
    audit = json.loads((REF / "summary.json").read_text())
    src = work.SOURCE / "gpu-001/raw"
    for p in (Path(work.__file__), work.BASE / "directory.npz", work.BASE / "posting_ids.i32",
              work.BASE / "staged/p35.npz", work.GT, src / "trace.npz", src / "pages.i32"):
        work.check_hash(p, manifest, audit["inputs"])
    work.check_hash(Path(__file__).resolve(), manifest)
    directory = dict(np.load(work.BASE / "directory.npz"))
    fixed = dict(np.load(work.BASE / "staged/p35.npz"))
    gt = np.load(work.GT)[256:1280]
    member = np.memmap(work.BASE / "posting_ids.i32", "<i4", "r")
    off = directory["record_offsets"]
    check(len(member) == off[-1] and np.array_equal(np.diff(off), directory["counts"]), "invalid postings")
    slot = work.physical_index(member, off, audit["tuple_slot"])
    ordered = {}
    for h in np.unique(fixed["selected_heads"][fixed["active"]]).astype(int):
        x = np.sort(slot[member[off[h]:off[h+1]]])
        check(len(x) and (np.diff(x) > 0).all(), f"empty or duplicate posting in list {h}")
        ordered[int(h)] = x
    pages = np.memmap(src / "pages.i32", "<i4", "r")
    with np.load(src / "trace.npz") as z:
        d = {k: v.astype("i8") for k, v in zip(z["columns"], z["data"].T)}
        answers = z["answer"]
    base = d["b"].cumsum() - d["b"]
    expected = np.flatnonzero((d["b"] == 64) & (d["split"] == 0))
    group = audit["groups"]["64"]
    check(len(expected) == 32 and sorted(b["i"] for b in group["batches"]) == expected.tolist(),
          "missing or repeated E016 row")
    seen = np.zeros(2048, "i4")
    batches = []
    for batch in group["batches"]:
        i, rep, lo, n = (batch[k] for k in ("i", "rep", "lo", "n"))
        check(all(d[k][i] == batch[k] for k in ("rep", "lo", "b", "n", "lists", "records", "distinct", "hits")),
              "E016 batch metadata changed")
        idx = slice(1024*rep+lo, 1024*rep+lo+64)
        seen[idx] += 1
        ans = answers[base[i]:base[i]+64]
        check(np.array_equal(ans, fixed["answers"][idx]), "E016 ordered answers differ from p35")
        path = REF / f"64_{i}.npz"
        work.check_hash(path, manifest, run["raw_sha256"])
        a = d["offset"][i]
        with np.load(path) as z:
            stats, files = audit_batch(batch, pages[a:a+n], z["pos"], z["ends"], z["count"],
                                       fixed["active"][idx], fixed["selected_heads"][idx], ans,
                                       gt[lo:lo+64], directory["heads"], ordered, slot)
        for suffix, data in files.items():
            with (out / f"{i}.{suffix}").open("xb") as f:
                data.tofile(f)
        batches.append(stats)
        del files
    totals = {k: sum(b[k] for b in batches) for k in
              ("n", "lists", "records", "distinct", "pairs", "duplicates", "shared_vectors", "b", "hits", "gt_covered")}
    check((seen == 1).all() and totals["hits"] == 19470 and totals["b"] == 2048
          and totals["pairs"] == 71473003, "frozen recall, coverage or unique pair count changed")
    hist = np.sum([b["mask_hist"] for b in batches], axis=0).tolist()
    result = dict(inputs=manifest, tuple_slot=audit["tuple_slot"], numpy=np.__version__, python=sys.version,
                  lists_checked=len(ordered), totals=totals, mask_hist=hist, recall=totals["hits"]/20480,
                  gt_coverage=totals["gt_covered"]/20480, batches=batches)
    with (out / "summary.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
