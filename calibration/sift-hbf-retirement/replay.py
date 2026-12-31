"""Compare a natural q0 demand refresh with and without one OCP 0x8/1 write report."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "build/hbf-ftl-audit"
ADJ = HERE.parent / "sift-hbf-adjacency"
IVF = HERE.parent / "sift-hbf-ivf-lists"
sys.path.insert(0, str(ADJ))
spec = importlib.util.spec_from_file_location("graph_search_sift", ADJ / "replay.py")
adj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adj)
sift = adj.sift
from hbf_ftl_address_layout import decode, sha256

PAGE = 4096
STRIDE = 64
WATERMARK = {"graph": 6, "ivf": 4}


def first_block(ledger, watermark):
    pages = defaultdict(set)
    with gzip.open(ledger, "rt") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["query"]) != 0:
                break
            page = int(row["page"])
            block = page - STRIDE * decode(page)[-1]
            pages[block].add(page)
            if len(pages[block]) == watermark:
                return block
    raise AssertionError("query has no qualifying source block")


def figures(media, command):
    media.send(command)
    tag, *fields = media.receive()
    assert tag == command
    return list(map(int, fields))


def ledger_bytes(ledger):
    rows = sorted((r["step"], r["stage"], r["page"], r["sha256"]) for r in ledger)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def run(task):
    path, retirement, args = task
    directory = IVF if path == "ivf" else ADJ
    scratch = args.ivf if path == "ivf" else args.graph
    prefix = "full" if path == "ivf" else "combined"
    files = (scratch / f"{prefix}.pages", scratch / f"{prefix}.payload")
    img = json.loads((scratch / "image.json").read_text())
    reference = json.loads((directory / "device-x0.json").read_text())["cases"][0]
    query = sift.vec_file(args.data / "sift_query.fvecs", 128, "<f4")[0]
    official = sift.vec_file(args.data / "sift_groundtruth.ivecs", 100, "<i4")[0, :10]
    watermark = WATERMARK[path]
    source = first_block(directory / "device-x0-pages.tsv.gz", watermark)
    offset = max(decode(int(line))[-1] for line in files[0].read_text().splitlines()
                 if (int(line) - STRIDE * decode(int(line))[-1]) == source)
    failure_offset = offset // 2
    failure_page = source + STRIDE * failure_offset
    options = ["--device-spares-per-bank", "0", "--retention", "86400000000000000", "85000", "1040"]
    if retirement:
        options += ["--program-fault", str(failure_page), "unusable", "1"]
    image = np.memmap(files[1], mode="r", dtype="u1").reshape(-1, PAGE)
    metadata_base = img["list_base"] if path == "ivf" else img["graph_first_logical_page"]
    ledger, snapshots = [], []
    tag = path + ("-retired" if retirement else "-control")
    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        trace = Path(tmp) / "wire"
        with sift.AddressMedia(args.server, files, sift.TIMING, watermark, False, trace, options) as media:
            def snapshot():
                snapshots.append((media.now, media.mapping(source)))
            def read(pages, stage, step):
                pages = list(map(int, pages))
                wanted = {p * PAGE: p for p in pages}
                assert wanted and len(wanted) == len(pages)
                offered = last = media.now
                media.send(f"READ bank {len(pages)} " + " ".join(f"{addr} {PAGE}" for addr in wanted))
                values = {}
                for _ in pages:
                    kind, addr, size, tick, *payload = media.receive()
                    assert kind == "PAGE" and int(size) == PAGE and int(tick) >= last and len(payload) == 1
                    last = int(tick)
                    p = wanted.pop(int(addr))
                    values[p] = bytes.fromhex(payload[0])
                    row = p if p < img["vector_pages"] else img["vector_pages"] + p - metadata_base
                    assert values[p] == image[row].tobytes()
                    ledger.append(dict(step=step, stage=stage, page=p, offered_ps=offered, ready_ps=last,
                                       sha256=hashlib.sha256(values[p]).hexdigest()))
                kind, tick, _, _, _, peak = media.receive()
                assert kind == "READ" and int(tick) == last and 0 < int(peak) <= media.frames
                media.now = last
                snapshot()
                return values
            for ch in range(2):
                for die in range(2):
                    media.command(f"TEMP {ch} {die} 85000")
            begin = media.now
            snapshot()
            def distances(ids, step):
                values = read(np.unique(ids // 8), "vector", step)
                vectors = np.stack([np.frombuffer(values[int(i) // 8], "<f4", 128,
                                                  offset=(int(i) % 8) * 512) for i in ids])
                return sift.score(vectors, query)
            if path == "ivf":
                centers = np.load(args.index / "centers.npy", mmap_mode="r")
                first = np.load(args.ivf / "first_page.npy")
                lengths = np.diff(np.load(args.index / "starts.npy"))
                cells = np.lexsort((np.arange(len(centers)), ((centers-query)**2).sum(axis=1)))[:8]
                assert cells.tolist() == reference["cells"]
                lists = read([p for c in cells for p in range(first[c], first[c+1])], "list", 0)
                list_ids, list_codes = [], []
                for c in cells:
                    buf = b"".join(lists[p] for p in range(first[c], first[c+1]))
                    n = int(lengths[c])
                    list_ids.append(np.frombuffer(buf, "<i8", n, offset=n*32))
                    list_codes.append(np.frombuffer(buf, "u1", n*32).reshape(n, 32))
                ids = np.concatenate(list_ids)
                approx = sift.score(np.concatenate(list_codes), query[::4])
                finalists = ids[np.lexsort((ids, approx))[:256]]
                assert finalists.tolist() == reference["ordered_candidates"]
                exact = distances(finalists, 1)
                answer = finalists[np.lexsort((finalists, exact))[:10]].tolist()
                route = dict(cells=cells.tolist(), entries=len(ids), finalists=sift.ids_digest(finalists))
            else:
                frontiers = []
                def score_nodes(ids, step):
                    frontiers.append(sift.ids_digest(ids))
                    return distances(ids, step)
                def neighbors(nodes, step):
                    pages = read(sorted({metadata_base + n // 32 for n in nodes}), "adjacency", step)
                    rows = []
                    for n in nodes:
                        buf = pages[metadata_base + n // 32]
                        row = np.frombuffer(buf, "<u4", 32, offset=(n % 32) * 128)
                        rows.append(row[row != adj.PADDING].astype(int).tolist())
                    return rows
                answer, parents, visited = adj.graph(query, img["entry"], score_nodes, neighbors)
                assert (parents, visited, frontiers) == (reference["parents"], reference["visited"], reference["frontier_digests"])
                route = dict(parents=parents, visited=visited, frontiers=frontiers)
            end = media.now
            assert answer == reference["answer"]
            hits = len(set(answer) & set(official.tolist()))
            assert hits == reference["official_hits"]
            media.command("DRAIN")
            drain = media.now
            snapshot()
            slots = figures(media, "RETIRED-SLOTS")
            counts, maintenance = media.counts(), figures(media, "MAINT")
            pool, physical, reasons = media.inventory(), media.physical_counts(), media.retention_counts()
            assert reasons["notices"] == 0 and reasons["disturb_refreshes"] == counts["refreshes"]
            assert pool["reserved"] == counts["inflight"] == 0 and slots[0] == int(retirement)
        publication = check_trace(trace, source, retirement, failure_page, offset+1, snapshots, slots, watermark)
        raw_publication = args.out / (tag + "-publication.log.gz")
        relevant_slots = {source, *(row[2] for row in publication["reservations"])}
        with trace.open("rb") as incoming, raw_publication.open("wb") as output:
            with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
                for line in incoming:
                    fields = line.split()
                    if fields[0] == b"NAND":
                        ch, die, bank, block = map(int, fields[4:8])
                        slot = ((block*256*32+die*16+bank)*2+ch)
                        keep = slot in relevant_slots and fields[1] in (b"sense-issue", b"program-issue",
                                                                       b"program-finish", b"erase-issue", b"erase-finish")
                    else:
                        keep = fields[0] in (b"START", b"RESERVE", b"COMMIT", b"PROGRAM-FAIL",
                                             b"RETIRE-REPORT", b"RETIRE-SLOT", b"RET-DUE")
                    if keep:
                        compressed.write(line)
    with gzip.open(directory / "device-x0-pages.tsv.gz", "rt") as file:
        ref = []
        for r in csv.DictReader(file, delimiter="\t"):
            if r["query"] != "0":
                break
            step = int(r["round"]) if path == "graph" else int(r["stage"] == "vector")
            ref.append(dict(step=step, stage=r.get("stage", r.get("label")), page=int(r["page"]), sha256=r["sha256"]))
        assert ledger_bytes(ref) == ledger_bytes(ledger)
    logfile = args.out / (tag + "-pages.tsv.gz")
    with logfile.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed) as txt:
            writer = csv.DictWriter(txt, fieldnames=list(ledger[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(ledger)
    result = dict(tag=tag, fixed_qid=0, page_map_sha256=sha256(files[0]), image_sha256=sha256(files[1]),
                  source_first_page=source, source_prefix_pages=offset+1, fault_offset=failure_offset,
                  source_equivalent_fault_address=failure_page, demand_watermark=watermark,
                  begin_ps=begin, query_ps=end-begin, drain_end_ps=drain, post_query_drain_ps=drain-end,
                  query_and_drain_ps=drain-begin, returned_pages=len(ledger), returned_bytes=len(ledger)*PAGE,
                  page_contents_by_stage_sha256=ledger_bytes(ledger), page_ledger=logfile.name,
                  page_ledger_sha256=sha256(logfile), publication_ledger=raw_publication.name,
                  publication_ledger_sha256=sha256(raw_publication), route=route, answer=answer, official_top10_hits=hits,
                  maintenance=counts, summed_migration_ps=maintenance[1], reasons=reasons,
                  physical=physical, pool=pool, retired_slots=slots[1:], publication=publication)
    print(tag, result["query_ps"], result["query_and_drain_ps"], flush=True)
    return result


def check_trace(trace, source, retirement, failure_page, length, snapshots, slots, watermark):
    attempts, reports, failures, retires, commits, nand = [], [], [], [], [], []
    with trace.open() as raw:
        for line in raw:
            fields = line.split()
            kind = fields[0]
            if kind == "NAND":
                if fields[1] in ("program-finish", "sense-issue", "erase-issue", "program-issue"):
                    at = int(fields[2])
                    ch, die, bank, block, off = map(int, fields[4:])
                    base = ((block*256*32 + die*16 + bank)*2 + ch)
                    nand.append((fields[1], at, base, off))
                continue
            if kind in ("RESERVE", "RETIRE-REPORT", "PROGRAM-FAIL", "RETIRE-SLOT", "COMMIT"):
                values = list(map(int, fields[1:]))
                if kind == "RESERVE" and values[0] == source:
                    attempts.append(values)
                elif kind == "COMMIT" and values[0] == source:
                    commits.append(values)
                elif kind == "RETIRE-REPORT":
                    reports.append(values)
                elif kind == "PROGRAM-FAIL":
                    failures.append(values)
                elif kind == "RETIRE-SLOT":
                    retires.append(values)
    assert len(attempts) == 1+int(retirement) and len(commits) == 1 and commits[0][:2] == [source, 1]
    start = attempts[0][-1]
    before = sum(action == "sense-issue" and base == source and t <= start for action, t, base, off in nand)
    assert before == watermark, (source, before, watermark)
    end = commits[0][-1]
    assert len(reports) == len(failures) == len(retires) == int(retirement)
    for i, (origin, old, dest, reserved) in enumerate(attempts):
        assert old == origin == source
        cutoff = retires[0][-1] if retirement and i == 0 else end
        programmed = [(t, off) for action, t, base, off in nand if action == "program-finish"
                      and base == dest and reserved <= t <= cutoff]
        expected = decode(failure_page)[-1]+1 if retirement and i == 0 else length
        assert [off for t, off in programmed] == list(range(expected))
        assert programmed[-1][0] < cutoff
    if retirement:
        failed_slot = attempts[0][2]
        assert failures[0][:2] == [failure_page, failed_slot] and reports[0][2:4] == [8, 1]
        assert reports[0][0] == failed_slot and reports[0][1] > 0
        assert retires[0][:3] == [source, failure_page, failed_slot] and slots == [1, failed_slot]
        assert start < failures[0][-1] < reports[0][-1] <= retires[0][-1] <= attempts[1][-1] < end
        assert attempts[1][2] != failed_slot
        assert not any(base == failed_slot and t > retires[0][-1] for _, t, base, _ in nand)
    assert not any(action == "sense-issue" and base == attempts[-1][2] and attempts[-1][-1] <= t < end
                   for action, t, base, off in nand)
    for t, mapping in snapshots:
        gen, *addr = mapping
        assert gen == int(t >= end)
        assert tuple(addr) == decode(attempts[-1][2] if gen else source)
    assert snapshots[0][1][0] == 0 and snapshots[-1][1][0] == 1
    return dict(demand_senses_before_first_refresh=before, reservations=attempts, program_failures=failures,
                retirement_reports=reports, slot_retirements=retires, commits=commits,
                successful_last_program_finish_ps=programmed[-1][0], new_destination_prefix_pages=length,
                snapshot_times_and_generations=[(t, m[0]) for t,m in snapshots],
                authoritative_mapping_before=snapshots[0][1], authoritative_mapping_after=snapshots[-1][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=AUDIT / "ftl-extended/release/rolling_page_server")
    parser.add_argument("--ivf", type=Path, default=AUDIT / "sift-ivf-lists")
    parser.add_argument("--graph", type=Path, default=AUDIT / "sift-adjacency")
    parser.add_argument("--index", type=Path, default=AUDIT / "sift-1m-check")
    parser.add_argument("--data", type=Path, default=Path("/home/kexin/DAC-2027-archive-20261211/data/sift"))
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--tmp", type=Path, default=AUDIT)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(path, retire, args) for path in ("ivf", "graph") for retire in (False, True)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        outcomes = list(pool.map(run, tasks))
    arms = {r["tag"]:r for r in outcomes}
    deltas = {}
    for path in WATERMARK:
        a, b = arms[path+"-control"], arms[path+"-retired"]
        for key in ("route", "answer", "image_sha256", "page_map_sha256", "returned_pages",
                    "page_contents_by_stage_sha256", "source_first_page"):
            assert a[key] == b[key]
        deltas[path] = {key:b[key]-a[key] for key in ("query_ps", "post_query_drain_ps", "query_and_drain_ps",
                                                        "summed_migration_ps")}
    summary = dict(server_sha256=sha256(args.server), timing_ps=list(sift.TIMING), temperature_mc=85000,
                   emitted_status=8, emitted_additional_info=1, deltas_ps=deltas, arms=arms)
    (args.out/"result.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
