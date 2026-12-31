"""Assemble full 30M global SPANN membership and page image; validate every ID's frequency."""

import argparse
import json
import subprocess
import numpy as np
from spann30_head import OUT, DATA
from spann_index import RECORD, PAGE


def prepare():
    counts = np.fromfile(OUT / "counts.i32", "<i4")
    whole = np.fromfile(OUT / "counts_full.i32", "<i4")
    ids = np.memmap(OUT / "posting_ids.i32", "<i4", "r")
    heads = np.load(OUT / "heads.npy")
    pages = (counts.astype("i8") * RECORD.itemsize + PAGE - 1) // PAGE
    offsets = np.r_[0, pages.cumsum()].astype("i4")
    records = np.r_[0, counts.cumsum()]
    freq = np.zeros(30_000_000, "u1")
    for off in range(0, len(ids), 2_000_000):
        np.add.at(freq, ids[off : off + 2_000_000], 1)
    assert np.all(freq[heads] == 0)
    freq[heads] += 1
    hist = np.bincount(freq)
    assert hist.size <= 4 and records[-1] == len(ids) and len(heads) == len(counts)
    with (OUT / "directory.partial").open("wb") as f:
        np.savez(
            f,
            counts=counts,
            offsets=offsets,
            record_offsets=records,
            heads=heads,
            occurrences=hist,
        )
    (OUT / "directory.partial").replace(OUT / "directory.npz")
    info = dict(
        heads=len(heads),
        raw=30_000_000,
        candidateHeads=32,
        replicas=3,
        maxCheck=128,
        officialPrecutOccurrences=int(whole.sum()),
        storedOccurrences=len(ids),
        storedPages=int(offsets[-1]),
        largest=int(counts.max()),
        largestPrecut=int(whole.max()),
        trimmedLists=int((whole != counts).sum()),
        nByCopies=hist.tolist(),
        percentileListSize=np.percentile(counts, [0, 50, 95, 99, 100]).tolist(),
        pathIndex="global BKT head from stratified 1M training; pinned SPTAG ApproximateRNG and SortSelections; 2048-page upstream FP32 cut; ID order within each FP16 page-aligned list",
    )
    (OUT / "index.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def audit_truth_membership():
    """Read actual retained postings, including memberships lost to the page cut."""
    val = OUT / "validation"
    prior = val / "gt_membership.npz"
    if not prior.exists():
        return
    with np.load(prior) as f:
        selected, before, resident = (
            f[k] for k in ("ids", "heads", "ids_that_are_heads")
        )
    directory = np.load(OUT / "directory.npz")
    records = directory["record_offsets"]
    posting_ids = np.memmap(OUT / "posting_ids.i32", "<i4", "r")
    inverse = np.full(30_000_000, -1, "i4")
    inverse[selected] = np.arange(len(selected), dtype="i4")
    after = np.full_like(before, -1)
    counts = np.zeros(len(selected), "i4")
    for begin in range(0, len(posting_ids), 2_000_000):
        idx = inverse[posting_ids[begin : begin + 2_000_000]]
        found = np.flatnonzero(idx >= 0)
        containing = np.searchsorted(records, begin + found, side="right") - 1
        for row, head in zip(idx[found], containing):
            after[row, counts[row]] = head
            counts[row] += 1
    after[resident, 0] = before[resident, 0]
    absent = [
        (int(v), int(h))
        for v, row, observed in zip(selected, before, after)
        for h in row
        if h >= 0 and h not in observed
    ]
    extra = [
        (int(v), int(h))
        for v, row, observed in zip(selected, before, after)
        for h in observed
        if h >= 0 and h not in row
    ]
    with (val / "gt_final.partial").open("wb") as f:
        np.savez(f, ids=selected, heads=after, ids_that_are_heads=resident)
    (val / "gt_final.partial").replace(val / "gt_final.npz")
    print(
        "Compared official cut index and the independently assigned held-out IDs",
        len(selected),
        "lost presort memberships",
        len(absent),
        "additional",
        len(extra),
        flush=True,
    )
    if extra:
        raise RuntimeError(f"Unexpected post-cut neighbors {extra[:5]}")


def verify():
    raw = np.memmap(DATA / "30m.f16", "<f2", "r", shape=(30_000_000, 512))
    ids = np.memmap(OUT / "posting_ids.i32", "<i4", "r")
    directory = np.load(OUT / "directory.npz")
    records = directory["record_offsets"]
    pages = directory["offsets"]
    image = np.memmap(OUT / "posting.f16.img", "u1", "r")
    assert image.size == int(pages[-1]) * PAGE
    rng = np.random.default_rng(2763)
    for pos in rng.integers(0, len(ids), size=8192):
        h = np.searchsorted(records, pos, side="right") - 1
        row = np.frombuffer(
            image,
            RECORD,
            1,
            int(pages[h]) * PAGE + int(pos - records[h]) * RECORD.itemsize,
        )[0]
        assert row["id"] == ids[pos] and np.array_equal(row["x"], raw[row["id"]])
    print(
        "8,192 independently sampled complete payload records matched global source IDs and vectors",
        flush=True,
    )
    # An unaligned record can straddle a source-group boundary. Rebuild the
    # entire containing page, including adjacent groups' payload and end padding.
    checked = 0
    for h in rng.choice(np.flatnonzero(directory["counts"] > 0), 32, replace=False):
        labels = ids[records[h] : records[h + 1]]
        splits = np.searchsorted(labels, np.arange(1, 30) * 1_000_000)
        page_numbers = set((splits[splits < len(labels)] * RECORD.itemsize) // PAGE)
        page_numbers.add((len(labels) * RECORD.itemsize - 1) // PAGE)
        for page in page_numbers:
            start = int(page) * PAGE
            first_record = start // RECORD.itemsize
            last_record = (start + PAGE + RECORD.itemsize - 1) // RECORD.itemsize
            source_ids = labels[first_record:last_record]
            expected = np.empty(len(source_ids), dtype=RECORD)
            expected["id"] = source_ids
            expected["x"] = raw[source_ids]
            leading = start - first_record * RECORD.itemsize
            payload = expected.tobytes()[leading : leading + PAGE].ljust(PAGE, b"\x00")
            absolute = int(pages[h]) * PAGE + start
            assert image[absolute : absolute + PAGE].tobytes() == payload
            checked += 1
    print(f"{checked} complete source-boundary and list-tail pages matched byte for byte", flush=True)


def main():
    from spann30_build import compile_tool

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-shards",
        type=int,
        default=0,
        help="number of complete source shards already in this exact partial image",
    )
    parser.add_argument("--group-shards", type=int, default=4)
    args = parser.parse_args()

    tool = compile_tool("pack")
    if not (OUT / "counts.i32").exists():
        subprocess.run(
            [str(tool), "merge", str(OUT), str(DATA / "30m.f16")], check=True
        )
    prepare()
    audit_truth_membership()
    image = OUT / "posting.f16.img"
    if not image.exists():
        partial = image.with_suffix(".img.partial")
        if args.resume_shards:
            size = int(np.load(OUT / "directory.npz")["offsets"][-1]) * PAGE
            if not partial.exists() or partial.stat().st_size != size:
                raise ValueError(
                    "resume requires the original full-size partially written image"
                )
        subprocess.run(
            [
                str(compile_tool("fill")),
                str(OUT),
                str(DATA / "30m.f16"),
                str(partial),
                str(args.resume_shards),
                "30",
                str(args.group_shards),
                "0",
                "4",
            ],
            check=True,
        )
        partial.replace(image)
    verify()


if __name__ == "__main__":
    main()
