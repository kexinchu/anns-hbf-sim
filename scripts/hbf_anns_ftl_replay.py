"""Replay IVF/graph logical page groups through the detailed HBF/FTL server."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


PAGE_BYTES = 4096
PROFILES = {"shared": (0, 2, 1), "split": (0, 2, 2), "refresh": (4, 2, 2)}
NAND_PS = (2_720_000, 20_000_000, 100_000_000)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phases(path, limit):
    with np.load(path, allow_pickle=False) as archive:
        names = [f"arr_{i}" for i in range(len(archive.files))]
        if set(names) != set(archive.files):
            raise ValueError("nonsequential page groups")
        result = []
        for name in names[:limit]:
            group = archive[name]
            if (group.ndim != 1 or not np.issubdtype(group.dtype, np.integer)
                    or not 0 < len(group) <= 8192 or len(set(group.tolist())) != len(group)
                    or group.min() < 0 or group.max() >= 524_288):
                raise ValueError(f"invalid page group {name}")
            result.append(group.tolist())
    if not result:
        raise ValueError("empty trace")
    return result


def measure(server, image, groups, profile, repeat, timeout):
    rows = [f"READ bank {len(group)} " + " ".join(f"{p * PAGE_BYTES} {PAGE_BYTES}" for p in group)
            for group in groups]
    result = subprocess.run([server, str(image), "--ftl", *map(str, (*profile, *NAND_PS))],
                           input="\n".join(["BEGIN", *rows * repeat, "DRAIN", "FTL", "QUIT", ""]),
                           text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr)
    stream = iter(result.stdout.splitlines())
    assert next(stream) == "READY 8" and next(stream) == "BEGIN 0"
    latencies, previous, demand_senses, requests = [], 0, 0, 0
    for group in groups * repeat:
        receipts, ready = set(), previous
        for _ in group:
            kind, addr, size, tick = next(stream).split()
            addr, size, tick = int(addr), int(size), int(tick)
            assert kind == "PAGE" and size == PAGE_BYTES and addr % PAGE_BYTES == 0 and tick >= ready
            receipts.add(addr // PAGE_BYTES)
            ready = tick
        kind, tick, senses, _, _, peak = next(stream).split()
        tick, senses, peak = int(tick), int(senses), int(peak)
        assert receipts == set(group) and kind == "READ" and tick == ready and 0 < peak <= 8
        assert 0 <= senses <= len(group)
        latencies.append(tick - previous)
        demand_senses += senses
        requests += len(group)
        previous = tick
    kind, drain = next(stream).split()
    assert kind == "DRAIN" and int(drain) >= previous
    kind, *counts = next(stream).split()
    refreshes, reads, programs, erases, senses, inflight = map(int, counts)
    assert kind == "FTL" and next(stream, None) is None and inflight == 0
    assert reads == programs and erases == refreshes and senses <= reads
    assert refreshes * profile[0] <= demand_senses
    predicted = predicted_copy_pages = None
    if profile[0] and demand_senses == requests:
        # Independent reference for the cold trace when each request senses
        # exactly once. Relocation preserves the original bank and block age
        # resets, so each complete threshold's worth induces one relocation.
        stride = 2 * profile[1] * 16
        age, prefix = Counter(), {}
        for group in groups:
            for p in group:
                block = p % stride, p // (stride * 256)
                age[block] += 1
                prefix[block] = max(prefix.get(block, 0), p // stride % 256 + 1)
        predicted = sum(n * repeat // profile[0] for n in age.values())
        predicted_copy_pages = sum((n * repeat // profile[0]) * prefix[b] for b, n in age.items())
        assert predicted == refreshes and predicted_copy_pages == programs
    # Per die, copy sense, program and erase do not overlap. Sum their busy
    # intervals across both channels for a lower bound on the final drain time.
    media_work_ps = senses * NAND_PS[0] + programs * NAND_PS[1] + erases * NAND_PS[2]
    assert int(drain) * 2 * profile[1] >= media_work_ps
    return dict(requests=requests, demand_senses=demand_senses, group_service_ps=latencies,
                demand_finish_ps=previous, drain_after_demand_ps=int(drain) - previous,
                refreshes=refreshes, copy_reads=reads, copy_programs=programs, copy_erases=erases,
                copy_senses=senses, expected_refreshes_all_sense=predicted,
                expected_copy_pages_all_sense=predicted_copy_pages,
                maintenance_media_work_ps=media_work_ps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("server", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=None)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()
    if (args.groups is not None and args.groups <= 0) or args.repeat <= 0 or args.timeout <= 0:
        p.error("groups, repeat and timeout must be positive")
    groups = phases(args.trace, args.groups)
    args.out.mkdir()
    image = args.out / "initialized-pages.txt"
    image.write_text("".join(f"{p}\n" for p in sorted({p for group in groups for p in group})))
    ident = dict(trace=str(args.trace.resolve()), trace_sha256=sha256(args.trace),
        binary_sha256=sha256(args.server), speed_grade=1,
        group_count=len(groups), repeat=args.repeat, sense_ps=NAND_PS[0], program_ps=NAND_PS[1],
        erase_ps=NAND_PS[2], clock="simulated media and HBM service between frozen demand groups")
    for name, profile in PROFILES.items():
        metrics = measure(str(args.server.resolve()), image, groups, profile, args.repeat, args.timeout)
        result = dict(ident, profile=name, threshold=profile[0], dies_per_channel=profile[1],
                      core_links_per_channel=profile[2], **metrics)
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, {key: value for key, value in metrics.items() if key != "group_service_ps"}, flush=True)


if __name__ == "__main__":
    main()
