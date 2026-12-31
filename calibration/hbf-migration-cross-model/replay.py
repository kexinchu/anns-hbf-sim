"""Compare 4 KiB serial copy dependencies on the EventLab and FlashLab physical device paths."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

PIN = "8ab183cc511770649c084eb58b048aabfc60afbc"
PAGE = 4096
LIFE_PS = 10_000_000_000
GEOMETRY = {"hbf-stacks": 1, "hbf-channels": 2, "hbf-dies-per-channel": 2,
            "hbf-planes-per-die": 16, "hbf-blocks-per-plane": 64, "hbf-pages-per-block": 256,
            "hbf-speed-grade": 1, "hbf-gc-low-watermark-pages": 0, "hbf-thermal-enable": False}
TIMES = {"baseline": (4000, 75000, 2000000), "longer_read": (8000, 75000, 2000000),
         "longer_program": (4000, 100000, 2000000), "shorter_erase": (4000, 75000, 1000000)}
WEAR_FIELDS = ("page_reads", "raw_physical_programs", "block_erases", "host_hbm_busy_ns",
               "mapping_lookup_ops", "gc_relocation_payload_bytes")
ACTUAL_COUNTS = ("senses", "programs", "erases")


def sha(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def eventlab(probe, pages, warm, timing):
    run = subprocess.run([probe, str(pages), str(int(warm)), *map(str, timing)],
                         capture_output=True, text=True, check=True, timeout=20)
    ops = []
    previous = None
    for line in run.stdout.splitlines():
        action, row, start, end, senses, erases, programs = line.split()
        row, start, end, senses, erases, programs = map(int, (row, start, end, senses, erases, programs))
        assert previous is None or start == previous
        previous = end
        ops.append(dict(op=action, row=row, ns=(end - start) / 1000,
                        senses=senses, erases=erases, programs=programs))
    return dict(ns=sum(x["ns"] for x in ops), ops=ops)


def flashlab(out, pages, warm, timing, preerased=False):
    import hbfsim
    from hbfsim_client import Transaction
    options = {**GEOMETRY, "hbf-initial-free-blocks-erased": preerased}
    for key, value in zip(("hbf-read-ns", "hbf-program-ns", "hbf-erase-ns"), timing):
        options[key] = value
    with hbfsim.open_session("4hbm-4hbf", options=options, out_dir=out,
                             static_hbf_blocks_per_plane=1, published_hbf_blocks_per_plane=32) as session:
        def perform(label, op, ppn):
            return session.run([Transaction(id=label, target="HBF_PHYSICAL", op=op,
                                            addr=ppn * PAGE, bytes=PAGE, issue_ns=0)], completions=True)
        if warm:
            warmup = perform("warm0", "R", 0)
            assert warmup.completions[0].physical_bytes == PAGE
        previous = session.hbf_wear_snapshot("before")
        origin = previous["completed_frontier_ns"]
        ops = []
        for row in range(pages):
            for op, ppn in (("R", row), ("W", 32 * 256 + row)):
                batch = perform(op + str(row), op, ppn)
                assert len(batch.completions) == 1 and batch.completions[0].logical_bytes == PAGE
                now = session.hbf_wear_snapshot("snapshot" + str(len(ops)))
                delta = now["completed_frontier_ns"] - previous["completed_frontier_ns"]
                assert math.isclose(batch.elapsed_ns, delta, abs_tol=1e-6)
                prior_totals = previous["device_workload_totals"]["hbf"]
                after_totals = now["device_workload_totals"]["hbf"]
                work = {k: after_totals[k] - prior_totals[k] for k in WEAR_FIELDS}
                assert work["host_hbm_busy_ns"] == work["gc_relocation_payload_bytes"] == work["mapping_lookup_ops"] == 0
                pec = now["block_erase_count_sum"] - previous["block_erase_count_sum"]
                assert pec == work["block_erases"]
                ops.append(dict(op=op, row=row, ns=delta, senses=work["page_reads"],
                                programs=work["raw_physical_programs"], erases=pec))
                previous = now
        assert previous["quiescence"]["verified"]
        # The snapshot omits the single static block of each plane. The tested
        # destination, block 32 of plane 0, is entry 31 in the writable array.
        ecc = previous["block_erase_counts"]
        assert sum(ecc) == ecc[31] == int(not preerased)
        return dict(ns=previous["completed_frontier_ns"] - origin, ops=ops)


def actual_host(server, out, pages, warm, timing):
    # Run the real retention trigger and FTL on the local service, retaining its
    # HBM staging. Compare its separate boundary to the transport-only probe.
    image = out / "pages"
    trace_path = out / "nand.trace"
    image.write_text("".join(f"{64 * i}\n" for i in range(pages)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
    env["HBF_FTL_TRACE"] = str(trace_path)
    init = ["READ rolling 1 0 4096"] if warm else []
    commands = init + [f"WAIT {LIFE_PS}", "DRAIN", "FTL", "RET", "MAP 0", "QUIT"]
    run = subprocess.run([server, image, "--ftl", "0", "2", "2", *(str(t * 1000) for t in timing),
                          "1", "--retention", str(LIFE_PS), "85000", "1100"],
                         input="\n".join(commands) + "\n", text=True, capture_output=True,
                         check=True, env=env, timeout=20)
    responses = [x.split() for x in run.stdout.splitlines()]
    ftl = next(list(map(int, x[1:])) for x in responses if x[0] == "FTL")
    assert ftl == [1, pages, pages, 1, pages - int(warm), 0]
    assert [x[1:] for x in responses if x[0] == "RET"] == [["1", "1", "0", "0"]]
    assert [x[1:] for x in responses if x[0] == "MAP"] == [["0", "1", "0", "0", "0", "32", "0"]]
    events = [line.split() for line in trace_path.read_text().splitlines()]
    start, end = [int(next(r for r in events if r[0] == name)[-1]) for name in ("START", "COMMIT")]
    commands = [r for r in events if r[0] == "NAND" and start <= int(r[2]) <= end
                and r[1] in ("sense-issue", "erase-issue", "program-issue")]
    expected = []
    for i in range(pages):
        if i or not warm:
            expected.append(("sense-issue", 0, i))
        if i == 0:
            expected.append(("erase-issue", 32, 0))
        expected.append(("program-issue", 32, i))
    assert [(r[1], int(r[-2]), int(r[-1])) for r in commands] == expected
    assert all(r[4:7] == ["0", "0", "0"] for r in commands)
    return dict(ns=(end - start) / 1000, copy_read_requests=ftl[1], copy_programs=ftl[2],
                physical_erases=ftl[3], physical_senses=ftl[4], final_mapped_block=32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="root build directory with eventlab-overlay and eventlab archive")
    parser.add_argument("server", type=Path, help="rolling_page_server with physical traces and retention")
    parser.add_argument("flashlab", type=Path, help="pinned FlashLab source with its build/hbfsim")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build, donor, server = (p.resolve() for p in (args.build, args.flashlab, args.server))
    archive = donor.parent / "flashlab.tar.gz"
    if archive.exists():
        with tarfile.open(archive) as tar:
            assert tar.pax_headers["comment"] == PIN
    else:
        assert subprocess.check_output(["git", "-C", donor, "rev-parse", "HEAD"], text=True).strip() == PIN
    sys.path.insert(0, str(donor))
    source = Path(__file__).resolve().parent / "eventlab_copy.cpp"
    library = build / "eventlab/libhbf_eventlab.a"
    report = dict(units="ns", flashlab_commit=PIN, flashlab_binary_sha256=sha(donor / "build/hbfsim"),
                  eventlab_library_sha256=sha(library), local_server_sha256=sha(server),
                  eventlab_probe_source_sha256=sha(source), geometry=GEOMETRY, parameters_ns=TIMES,
                  request="Serialized read from source block 0 then write to destination block 32, page i. All in channel 0/die 0/bank 0. Warm arms pre-read source page zero only.",
                  scenarios={})
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        probe = tmp / "eventlab-copy"
        subprocess.run(["c++", "-O2", "-std=c++20", "-I" + str(build / "eventlab-overlay/include"),
                        str(source), str(library), "-o", str(probe)], check=True)
        for pages in (1, 4):
            for warm in (False, True):
                case = f"{pages}p-{'warm_first' if warm else 'cold'}"
                points = {}
                for label, timing in TIMES.items():
                    work = tmp / f"{case}-{label}"
                    work.mkdir()
                    local = eventlab(probe, pages, warm, timing)
                    external = flashlab(work / "flashlab", pages, warm, timing)
                    for x in (local, external):
                        assert len(x["ops"]) == 2 * pages
                        for j, record in enumerate(x["ops"]):
                            op, row = ("W" if j % 2 else "R"), j // 2
                            assert (record["op"], record["row"]) == (op, row)
                            expected_counts = (int(op == "R" and (row > 0 or not warm)),
                                               int(op == "W"), int(op == "W" and row == 0))
                            assert tuple(record[k] for k in ACTUAL_COUNTS) == expected_counts, (record, expected_counts)
                    host = actual_host(server, work, pages, warm, timing)
                    points[label] = dict(eventlab=local, flashlab=external, eventlab_retention=host)
                slopes = {}
                expected_slopes = (pages - int(warm), pages, 1)
                for engine in ("eventlab", "flashlab", "eventlab_retention"):
                    slopes[engine] = []
                    for i, label in enumerate(("longer_read", "longer_program", "shorter_erase")):
                        slope = ((points[label][engine]["ns"] - points["baseline"][engine]["ns"]) /
                                 (TIMES[label][i] - TIMES["baseline"][i]))
                        slopes[engine].append(slope)
                        assert abs(slope - expected_slopes[i]) < 1e-4, (case, engine, label, slope)
                report["scenarios"][case] = dict(expected_slopes=expected_slopes,
                                                  measured_slopes=slopes, points=points)
        # FlashLab-only positive control. The local service has no equivalent
        # snapshot state that can skip mandatory page-zero erase.
        installed = {}
        for key in ("baseline", "shorter_erase"):
            run = flashlab(tmp / ("installed-" + key), 1, False, TIMES[key], preerased=True)
            assert sum(o["erases"] for o in run["ops"]) == 0
            installed[key] = run
        assert math.isclose(installed["baseline"]["ns"], installed["shorter_erase"]["ns"], abs_tol=1e-6)
        report["flashlab_only_preerased_destination"] = installed
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
