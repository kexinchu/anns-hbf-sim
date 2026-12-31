"""Compare full-corpus and compact LAION address layouts using archived CUDA queries.

The two-channel, two-die physical profile and 4 KiB gather units match the CUDA
physical audit. Reads follow its recorded page sets and GPU wait intervals.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile

import numpy as np

from hbf_ftl_anns_closure import Media, PAGE


ARMS = ("ivf", "graph-exact")
QUERY_ORDER = (0, 1, 0, 1)
GEOMETRY = (2, 2, 16, 256)
RD_FIELDS = ("demand_senses", "copy_senses", "total_senses", "peak_per_erase_epoch",
             "epochs_reaching_x", "epochs_exceeding_x", "senses_above_x")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def decode(page):
    channels, dies, banks, pages_per_block = GEOMETRY
    local, channel = divmod(page, channels)
    row, bank = divmod(local, banks)
    offset, die = divmod(row, dies)
    block, position = divmod(offset, pages_per_block)
    return channel, die, bank, block, position


def geometry(pages):
    prefixes, bank_counts, lane_counts = {}, Counter(), Counter()
    for logical in pages:
        channel, die, bank, block, offset = decode(logical)
        key = channel, die, bank, block
        prefixes[key] = max(prefixes.get(key, 0), offset + 1)
        bank_counts[channel, die, bank] += 1
        lane_counts[channel, die] += 1
    return dict(pages=sum(lane_counts.values()), live_blocks=len(prefixes),
                prefix_sum=sum(prefixes.values()), prefix_max=max(prefixes.values()),
                prefix_hist=dict(sorted(Counter(prefixes.values()).items())),
                lane_counts=[lane_counts[c, d] for c in range(2) for d in range(2)],
                bank_counts=[bank_counts[c, d, b] for c in range(2) for d in range(2) for b in range(16)]), prefixes


def cap_address_space():
    maximum = 7 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (maximum, maximum))


class AddressMedia(Media):
    """Use the common byte-return protocol with a bounded full-corpus server."""

    def __init__(self, server, files, timing, threshold, strict, trace, options=(), frames=8):
        pages, payload = files
        self.payload = True
        self.now = self.requests = self.senses = 0
        command = [str(server), str(pages), "--ftl", str(threshold), *map(str, timing), "--pool", "3"]
        if strict:
            command.append("--disturb-headroom")
        self.frames = frames
        if frames != 8:
            command.extend(("--frames", str(frames)))
        command.extend(map(str, options))
        env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
        env["HBF_PAYLOAD_IMAGE"] = str(payload)
        if trace is None:
            env.pop("HBF_FTL_TRACE", None)
        else:
            env["HBF_FTL_TRACE"] = str(trace)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, env=env, preexec_fn=cap_address_space)
        try:
            assert self.receive() == ["READY", str(frames)]
        except BaseException:
            self.process.kill()
            self.process.wait()
            raise

    def wait_gap(self, gaps):
        gap = next(gaps)
        if gap:
            previous = self.now
            self.command(f"WAIT {gap}")
            assert self.now == previous + gap + 1

    def physical_counts(self):
        self.send("RD-PHYS")
        kind, *counts = self.receive()
        assert kind == "RD-PHYS"
        return dict(zip(RD_FIELDS, map(int, counts), strict=True))


def write_corpus_image(scratch, base, base_path):
    pages, payload = scratch / "full.pages", scratch / "full.payload"
    with pages.open("w") as writer:
        writer.writelines(f"{page}\n" for page in range(len(base) // 2))
    with base_path.open("rb") as src, payload.open("wb") as dst:
        src.seek(base.offset)
        shutil.copyfileobj(src, dst, 8 * 1024**2)
    assert payload.stat().st_size == base.nbytes
    return pages, payload


def load_queries(archive, arm, reference):
    source = archive / f"graph-v1/{arm}-b1-i24-p40-s0-n4-validation-pages.npz"
    rounds = 1 if arm == "ivf" else 24
    with np.load(source) as batch:
        traces = [[sorted(map(int, batch[f"arr_{rounds * j + r}"])) for r in range(rounds)] for j in range(2)]
    for j, groups in enumerate(traces):
        data = json.dumps(groups, separators=(",", ":")).encode()
        assert hashlib.sha256(data).hexdigest() == reference["records"][j]["checked_round_page_sets_sha256"]
    return source, traces, sorted({page for groups in traces for group in groups for page in group})


def trace_counts(path, threshold):
    epoch, migrating = Counter(), {}
    senses_by_lane, starts_by_lane = [0] * 4, [0] * 4
    demand = copy = peak = reaching = exceeding = excess = commits = peak_spares = 0
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        for line in stream:
            fields = line.split()
            if fields[0] in ("RESERVE", "COMMIT"):
                logical = int(fields[1])
                lane = decode(logical)[:2]
                if fields[0] == "RESERVE":
                    assert lane not in migrating
                    migrating[lane] = logical
                    starts_by_lane[2 * lane[0] + lane[1]] += 1
                    peak_spares = max(peak_spares, len(migrating))
                else:
                    assert migrating.pop(lane) == logical
                    commits += 1
            elif fields[:2] == ["NAND", "erase-finish"]:
                epoch.pop(tuple(map(int, fields[4:8])), None)
            elif fields[:2] == ["NAND", "sense-issue"]:
                address = tuple(map(int, fields[4:8]))
                epoch[address] += 1
                count = epoch[address]
                peak = max(peak, count)
                if threshold:
                    reaching += count == threshold
                    exceeding += count == threshold + 1
                    excess += count > threshold
                senses_by_lane[2 * address[0] + address[1]] += 1
                if address[:2] in migrating:
                    copy += 1
                else:
                    demand += 1
    assert not migrating
    values = demand, copy, demand + copy, peak, reaching, exceeding, excess
    return dict(zip(RD_FIELDS, values)), dict(migration_commits=commits, peak_simultaneous_spares=peak_spares,
                                               physical_senses_by_lane=senses_by_lane,
                                               migration_starts_by_lane=starts_by_lane)


def query(media, arm, groups, addresses, base, waits):
    media.command("BEGIN")
    gaps = iter(waits)
    service = 0
    media.wait_gap(gaps)  # Upload the query.
    for group in groups:
        media.wait_gap(gaps)  # IVF candidate selection or graph frontier generation.
        previous = media.now
        returned = media.fetch_pages([addresses[p] for p in group], 0, PAGE)
        service += media.now - previous
        for original in group:
            assert returned[addresses[original]] == base[2 * original:2 * original + 2].tobytes()
        media.wait_gap(gaps)  # Score returned vectors.
        if arm == "graph-exact":
            media.wait_gap(gaps)  # Merge frontier.
    if arm == "graph-exact":
        media.wait_gap(gaps)  # Read out the final beam.
    assert next(gaps, None) is None
    return service


def replay(args, arm, layout, files, traces, corpus, base, reference, threshold, strict, expected_blocks):
    addresses = {old: old if layout == "full" else i for i, old in enumerate(corpus)}
    name = f"{arm}-{layout}-{threshold}" + ("-headroom" if strict else "")
    trace = args.out / f"{name}.trace"
    with AddressMedia(args.server, files, reference["ftl_parameters"][1:], threshold, strict, trace) as media:
        for page in addresses.values():
            assert media.mapping(page) == (0, *decode(page))
        times = [query(media, arm, traces[j], addresses, base, gaps)
                 for j, gaps in zip(QUERY_ORDER, reference["modeled_gpu_wait_ps"], strict=True)]
        before = media.now
        media.command("DRAIN")
        stats, physical, pool = media.counts(), media.physical_counts(), media.inventory()
        assert not stats["inflight"] and pool["live"] == expected_blocks
        assert pool["free"] == pool["spares"] == 12 and not pool["reserved"]
    independent, pressure = trace_counts(trace, threshold)
    assert independent == physical and pressure["migration_commits"] == stats["refreshes"]
    if strict:
        assert not physical["senses_above_x"] and physical["peak_per_erase_epoch"] <= threshold
    if layout == "compact" and not strict and threshold == reference["ftl_parameters"][0]:
        assert times == [record["media_ps"] for record in reference["records"]]
        assert physical == reference["stats"]["physical"]
    compressed = trace.with_suffix(".trace.gz")
    with trace.open("rb") as src, gzip.open(compressed, "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    trace.unlink()
    print(name, f"{stats['refreshes']} migrations, peak {physical['peak_per_erase_epoch']}", flush=True)
    return dict(layout=layout, threshold=threshold, headroom=strict, query_media_ps=times, drain_ps=media.now-before,
                ftl=stats, rd_phys=physical, pool=pool, checked_page_returns=media.requests,
                trace=compressed.name, **pressure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "archive", "reference", "out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--profiles", nargs="+", choices=("off", "trigger", "strict"),
                        default=("off", "trigger", "strict"))
    parser.add_argument("--strict-threshold", type=int, default=268)
    args = parser.parse_args()
    if "strict" in args.profiles and args.strict_threshold <= GEOMETRY[-1]:
        parser.error("--strict-threshold must leave one demand sense after a 256-page copy")
    args.out.mkdir(parents=True, exist_ok=True)
    base_path = args.archive / "data/base.npy"
    base = np.load(base_path, mmap_mode="r")
    assert base.shape == (1_000_000, 512) and base.dtype == np.dtype("<f4") and base.flags.c_contiguous
    full, full_prefix = geometry(range(len(base) // 2))
    report = dict(server_sha256=sha256(args.server), base_npy_sha256=sha256(base_path), query_order=QUERY_ORDER,
                  geometry=GEOMETRY, full_corpus=full, bank_count_order="channel, die, bank", cases={})
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        original = write_corpus_image(Path(tmp), base, base_path)
        for arm in args.arms:
            folder = args.reference / arm
            ref_file = folder / "result.json"
            reference = json.loads(ref_file.read_text())["profiles"]["physical_trigger"]
            assert reference["ftl_parameters"][1:] == [2, 2, 2720000, 20000000, 100000000, 1]
            assert [record["query"] for record in reference["records"]] == list(QUERY_ORDER)
            source, traces, corpus = load_queries(args.archive, arm, reference)
            active, active_prefix = geometry(corpus)
            compact, compact_prefix = geometry(range(len(corpus)))
            compact_files = folder / "pages.txt", folder / "payload.bin"
            assert list(map(int, compact_files[0].read_text().split())) == list(range(len(corpus)))
            assert compact_files[1].stat().st_size == len(corpus) * PAGE
            with gzip.open(args.out / f"{arm}-prefixes.tsv.gz", "wt") as listing:
                listing.write("layout\tchannel\tdie\tbank\tblock\tprefix_pages\n")
                tables = (("sparse_original", active_prefix), ("full_original", {k: full_prefix[k] for k in active_prefix}),
                          ("compact", compact_prefix))
                for label, prefixes in tables:
                    for key, length in sorted(prefixes.items()):
                        listing.write("\t".join(map(str, (label, *key, length))) + "\n")
            threshold = reference["ftl_parameters"][0]
            index = dict(zip(corpus, range(len(corpus))))
            case = report["cases"][arm] = dict(trace_sha256=sha256(source), reference_sha256=sha256(ref_file),
                sparse_original_geometry=active, compact=compact,
                full_original_active_prefix_pages=sum(full_prefix[k] for k in active_prefix),
                original_active_blocks_headroom_infeasible=sum(full_prefix[k] >= threshold for k in active_prefix),
                query_geometry=[], data=[])
            for groups in traces:
                pages = sorted({p for group in groups for p in group})
                case["query_geometry"].append(dict(original=geometry(pages)[0], compact=geometry([index[p] for p in pages])[0]))
            for profile in args.profiles:
                value = {"off": 0, "trigger": threshold, "strict": args.strict_threshold}[profile]
                for layout, files, blocks in (("compact", compact_files, compact["live_blocks"]),
                                              ("full", original, full["live_blocks"])):
                    case["data"].append(replay(args, arm, layout, files, traces, corpus, base, reference, value,
                                               profile == "strict", blocks))
                    (args.out / "verdict.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
