"""Pair actual SIFT1M frontiers across HBF-ANNS and SlugLab's native MQSim adapter."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "build/hbf-ftl-audit"
SOURCE = AUDIT / "slug-reference/HBFSim-696cc8418e2d2375cdfd249ca5833dfd97e1e0f2"
BUILD = AUDIT / "slug-reference/build"
DATA = Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
SIFT = AUDIT / "sift-1m-check"
spec = importlib.util.spec_from_file_location("sift_reference", HERE.parent / "sift-hbf/replay.py")
sift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sift)


def build_driver():
    driver = BUILD / "anns_replay"
    subprocess.run(["c++", "-std=c++20", "-O2", "-I"+str(SOURCE/"include"),
                    HERE/"mqsim_replay.cpp", BUILD/"libhbfsim_core.a", BUILD/"libmqsim_hbf.a",
                    "-ldl", "-lcrypto", "-o", driver], check=True)
    return driver


def invoke(driver, path, width, latency, rate=1000, bits=128):
    result = subprocess.run([driver, SOURCE/"configs/profiles/nominal.json", path, str(width),
                             str(latency), str(rate), str(bits)], capture_output=True, text=True, check=True)
    return [list(map(int, line.split())) for line in result.stdout.splitlines()]


def get_stream(algorithm, count):
    meta = sift.rpath(DATA, SIFT)[algorithm]
    search = sift.ivf if algorithm == "ivf" else sift.graph_search
    vectors = sift.vec_file(DATA/"sift_base.fvecs", 128, "<f4")
    queries = sift.vec_file(DATA/"sift_query.fvecs", 128, "<f4")
    expected = json.loads((HERE.parent/"sift-hbf-service-distribution"/
                           f"{algorithm}-forward-s1-x0.json").read_text())["queries"]
    stream, order = [], []
    for row in expected[:count]:
        qid = row["qid"]
        order.append(qid)
        groups, byte_hash = [], hashlib.sha256()
        def get(ids):
            pages = np.unique(ids//8).tolist()
            group = len(groups)
            assert row["frontier"][group][0] == len(pages)
            assert row["frontier"][group][2] == sift.ids_digest(ids)
            groups.append(pages)
            stream.append((qid,group,pages))
            byte_hash.update(len(pages).to_bytes(4, "little"))
            for page in pages:
                byte_hash.update(page.to_bytes(4, "little"))
                byte_hash.update(vectors[page*8:page*8+8].tobytes())
            return sift.score(vectors[ids], queries[qid])
        answer, _ = search(queries[qid], meta, get)
        assert answer == row["answer"] and len(groups) == len(row["frontier"])
        assert byte_hash.hexdigest() == row["payload_sha256"]
    return stream, order, vectors


def compare(driver, server, algorithm, count, widths, latencies, scratch):
    stream, order, vectors = get_stream(algorithm,count)
    # The default bank cache evicts in fill order. A hit does not change it.
    # At width one the offered order is also the physical service order.
    misses_by_group = []
    banks = [[] for _ in range(256)]
    for _, _, pages in stream:
        misses = 0
        for page in pages:
            bank = banks[page % len(banks)]
            if page not in bank:
                misses += 1
                bank.append(page)
                if len(bank) > 2:
                    bank.pop(0)
        misses_by_group.append(misses)
    path = scratch / (algorithm+".txt")
    path.write_text("".join(" ".join(map(str,[qid, group, *pages]))+"\n" for qid,group,pages in stream))
    result = {}
    for latency in latencies:
        by_width = {}
        for width in widths:
            rows = invoke(driver, path, width, latency)
            assert len(rows) == len(stream)
            counters = {q:dict(groups=0, pages=0, hbf_ps=0, mq_ns=0, media_ns=0, extra_ns=0) for q in order}
            group_ns = []
            timing = (1, 1, latency*1000, 75_000_000, 2_000_000_000, 3)
            with sift.AddressMedia(server, (SIFT/"full.pages", SIFT/"full.payload"),
                                   timing, 0, False, None, options=("--ocp-512gib",), frames=width) as local:
                for (qid, group, pages), (rq, rg, native_count, elapsed, raw, sensed, extra) in zip(stream, rows, strict=True):
                    assert (rq, rg, native_count) == (qid, group, len(pages))
                    assert sensed >= latency * native_count and 0 < raw <= elapsed
                    begin = local.now
                    before_senses = local.senses
                    for i in range(0, len(pages), width):
                        batch = pages[i:i+width]
                        got = local.fetch_pages(batch, 0, sift.PAGE)
                        for page in batch:
                            assert got[page] == vectors[page*8:page*8+8].tobytes()
                    ps = local.now - begin
                    demands = local.senses - before_senses
                    if width == 1:
                        assert demands == misses_by_group[len(group_ns)], (qid, group, demands)
                    c = counters[qid]
                    c["groups"] += 1
                    c["pages"] += native_count
                    c["hbf_ps"] += ps
                    c["mq_ns"] += elapsed
                    c["media_ns"] += sensed
                    c["extra_ns"] += extra
                    group_ns.append([qid, group, native_count, ps, elapsed, raw, demands])
                local.command("DRAIN")
                physical = local.physical_counts()
                requests = sum(len(p) for _,_,p in stream)
                distinct = len({v for _,_,pages in stream for v in pages})
                assert local.requests == requests and local.senses == physical["demand_senses"]
                assert distinct <= local.senses <= requests and physical["copy_senses"] == 0
                if width == 1:
                    assert local.senses == sum(misses_by_group)
            by_width[width] = dict(queries=counters, groups=group_ns, local_rd=physical)
            print(algorithm,latency,width,sum(c["pages"] for c in counters.values()),flush=True)
        result[latency] = by_width
    return {"sha256_frontiers_text":sift.sha256(path), "query_ids":order,
            "independent_width_one_bank_misses":sum(misses_by_group), "matrix":result}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, default=AUDIT/"read-error-build/rolling_page_server")
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--scratch", type=Path, default=AUDIT/"slug-anns")
    ap.add_argument("--out", type=Path, default=HERE/"result.json")
    ap.add_argument("--widths", nargs="+", type=int, default=[1,8,64])
    ap.add_argument("--latencies", nargs="+", type=int, default=[2720,5440])
    args = ap.parse_args()
    args.scratch.mkdir(parents=True,exist_ok=True)
    driver = build_driver()
    single = args.scratch/"single.txt"
    single.write_text("0 0 0\n")
    calibration = {}
    for bits in (8,128):
        calibration[bits] = {rate:invoke(driver,single,1,2720,rate,bits)[0][3:]
                             for rate in (250,500,800,1000,1250,1600,2000)}
        base = calibration[bits][1600][0]
        for rate, (elapsed, raw, sensed, extra) in calibration[bits].items():
            assert elapsed == raw == base + (4096 // (bits // 8)) * (1000 // rate)
            assert extra == 0 and sensed == calibration[bits][1600][2]
    report = {"server_sha256":sift.sha256(args.server), "external_driver_sha256":sift.sha256(driver),
              "source_commit":SOURCE.name.split("-",1)[1], "mqsim_commit":"51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16",
              "group_fields":["qid","ordinal","offered_pages","hbf_ps","mq_modeled_ns","mq_raw_ns","hbf_demand_senses"],
              "input":json.loads((SIFT/"metadata.json").read_text()),
              "single_native_ns_elapsed_raw_media_extra":calibration}
    for algorithm in ("ivf","graph"):
        report[algorithm] = compare(driver,args.server,algorithm,args.queries,args.widths,args.latencies,args.scratch)
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
