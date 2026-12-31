"""Run byte-fed reranking and dependent graph expansion on frozen LAION inputs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np

from hbf_ftl_anns_closure import Media, PAGE


ROUNDS = 8
SEEDS = (0, 250000, 500000, 750000)
BEAM = 32
WIDTH = 2
THRESHOLD = 12
RETENTION = (100_000_000_000, 85_000, 1040)
IDLE_PS = 43_000_000_000
THERMAL_SAMPLE_PS = 50_000_000
QUERY_ORDER = (0, 1, 0, 1)


@dataclass(frozen=True)
class Profile:
    name: str | int
    threshold: int
    spares: int | None = None
    prescribed_mc: int | None = None
    top_power_uw: int | None = None


def thermal_profile(target, profile, sample_ps):
    # Synthetic two-height stack. With a 5 W upper-layer source and idle
    # NAND the steady rises above ambient are 2 K and 10 K, respectively.
    path = target / f"{profile.name}.thermal"
    path.write_text(
        "layers 2\nambient_mC 85000\ncapacity_nJ_per_K 100000\n"
        "vertical_uW_per_K 625000\nsink_uW_per_K 2500000\n"
        f"sample_ps {sample_ps}\nsense_pJ 300000\n"
        "program_pJ 3000000\nerase_pJ 3000000\nlane_layers 0 1 0 1\n"
        f"layer_power_uW 0 {profile.top_power_uw}\n")
    return path


def read_thermal_layers(media, sample_ps, layers_count=2):
    layers = []
    for height in range(layers_count):
        media.send(f"THERM {height}")
        op, layer, sample, temp, senses, programs, erases = media.receive()
        assert op == "THERM" and int(layer) == height
        assert 0 <= media.now - int(sample) < sample_ps
        layers.append(dict(layer=height, sample_ps=int(sample), temp_mc=float(temp),
                           senses=int(senses), programs=int(programs), erases=int(erases)))
    return layers


def hash_bytes(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_scores(base, query, ids):
    delta = base[ids].astype(np.float64) - query
    return dict(zip(ids, np.sum(delta * delta, axis=1).tolist()))


def reference_graph(base, graph, query):
    seen, expanded, rounds = set(SEEDS), set(), []
    for step in range(ROUNDS + 1):
        scores = direct_scores(base, query, sorted(seen))
        beam = sorted(seen, key=lambda i: (scores[i], i))[:BEAM]
        parents = [i for i in beam if i not in expanded][:WIDTH]
        if not parents or step == ROUNDS:
            break
        rounds.append(parents)
        expanded.update(parents)
        seen.update(int(i) for i in graph[parents].ravel())
    return sorted((scores[i], i) for i in seen)[:10], rounds, seen


def closure_image(out, base, candidates):
    corpus_pages = sorted({i // 2 for i in candidates})
    image, payload = out / "pages.txt", out / "payload.bin"
    image.write_text("".join(f"{i}\n" for i in range(len(corpus_pages))))
    digests = []
    with payload.open("wb") as stream:
        for p in corpus_pages:
            page = np.asarray(base[2 * p:2 * p + 2], dtype="<f4").tobytes()
            assert len(page) == PAGE
            stream.write(page)
            digests.append(hashlib.sha256(page).digest())
    return dict(zip(corpus_pages, range(len(corpus_pages)))), image, payload, digests


def hbf_scores(media, query, ids, layout, digests):
    pages = sorted({layout[i // 2] for i in ids})
    payload = media.fetch_pages(pages, 0, PAGE)
    assert all(hashlib.sha256(data).digest() == digests[p] for p, data in payload.items()), (
        "delivered LAION page differs from the corpus")
    decoded = {p: np.frombuffer(data, dtype="<f4").reshape(2, 512) for p, data in payload.items()}
    return {i: math.fsum((float(x) - y) ** 2 for x, y in zip(decoded[layout[i // 2]][i % 2], query))
            for i in ids}


def delivered_graph(media, graph, query, layout, digests):
    scores = hbf_scores(media, query, SEEDS, layout, digests)
    expanded, rounds = set(), []
    for _ in range(ROUNDS):
        beam = heapq.nsmallest(BEAM, ((score, i) for i, score in scores.items()))
        parents = [i for _, i in beam if i not in expanded][:WIDTH]
        if not parents:
            break
        rounds.append(parents)
        expanded.update(parents)
        fresh = sorted({int(n) for i in parents for n in graph[i]} - scores.keys())
        if fresh:
            scores.update(hbf_scores(media, query, fresh, layout, digests))
    return heapq.nsmallest(10, ((score, i) for i, score in scores.items())), rounds


def verify_scores(actual, expected):
    assert [i for _, i in actual] == [i for _, i in expected]
    np.testing.assert_allclose([s for s, _ in actual], [s for s, _ in expected], rtol=1e-12, atol=1e-12)


@dataclass
class LaionArchive:
    base: np.ndarray
    graph: np.ndarray
    queries: np.ndarray
    truth: np.ndarray
    candidates: np.ndarray
    candidates_path: Path

    @classmethod
    def load(cls, path):
        archive = path / "graph-v1"
        base = np.load(path / "data/base.npy", mmap_mode="r")
        graph = np.load(archive / "graph.npy", mmap_mode="r")
        queries = np.load(archive / "query.npy", mmap_mode="r")[:2].astype(np.float64)
        truth = np.load(archive / "truth.npy", mmap_mode="r")[:2]
        candidates_path = archive / "ivf-b128-i32-p40-s0-n1024-precision-native-fp32-candidates.npy"
        candidates = np.load(candidates_path, mmap_mode="r")[:2]
        assert base.shape == (1_000_000, 512) and graph.shape == (len(base), 64)
        assert queries.shape == (2, 512) and candidates.shape == (2, 256) and truth.shape == (2, 10)
        assert candidates.min() >= 0 and candidates.max() < len(base)
        assert all(len(set(row)) == len(row) for row in candidates)
        return cls(base, graph, queries, truth, candidates, candidates_path)

    def reference_queries(self, arm):
        if arm == "graph":
            return [reference_graph(self.base, self.graph, q) for q in self.queries]
        assert arm == "ivf"
        refs = []
        for query, ids in zip(self.queries, self.candidates):
            scores = direct_scores(self.base, query, ids.tolist())
            top = sorted((score, node) for node, score in scores.items())[:10]
            refs.append((top, [], set(scores)))
        return refs

    def replay(self, arm, media, layout, digests, refs):
        answers, recall, paths, durations = [], [], [], []
        for j in QUERY_ORDER:
            start = media.now
            query = self.queries[j].tolist()
            if arm == "ivf":
                scores = hbf_scores(media, query, self.candidates[j].tolist(), layout, digests)
                found, path = sorted((s, i) for i, s in scores.items())[:10], []
            else:
                found, path = delivered_graph(media, self.graph, query, layout, digests)
            verify_scores(found, refs[j][0])
            assert path == refs[j][1]
            ids = [i for _, i in found]
            answers.append(ids)
            recall.append(len(set(ids) & set(self.truth[j])) / 10)
            paths.append(path)
            durations.append(media.now - start)
        return dict(answers=answers, recall_at_10=recall, frontier_path=paths, response_ps=durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pool", type=int, help="compare with shared spare blocks per die")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--retention-replay", action="store_true",
                        help="compare two prescribed per-die temperatures at an accelerated reference lifetime")
    replay.add_argument("--thermal-replay", action="store_true",
                        help="compare coupled-layer operation heating with and without upper-layer background power")
    parser.add_argument("--thermal-sample-ps", type=int, default=None,
                        help="temperature-to-retention sampling interval for the coupled thermal replay")
    parser.add_argument("--retention-lead-ps", type=int,
                        help="start migration this much reference-equivalent time before expiry; audit late commits")
    args = parser.parse_args()
    if args.pool is not None and not 1 <= args.pool <= 1024:
        parser.error("--pool must be in [1, 1024]")
    if args.thermal_sample_ps is not None and (not args.thermal_replay or args.thermal_sample_ps <= 0):
        parser.error("--thermal-sample-ps requires --thermal-replay and a positive interval")
    if args.retention_lead_ps is not None and (not (args.thermal_replay or args.retention_replay)
                                               or not 0 <= args.retention_lead_ps < RETENTION[0]):
        parser.error("--retention-lead-ps requires a retention replay and a lead below the reference lifetime")
    sample_ps = args.thermal_sample_ps or THERMAL_SAMPLE_PS
    args.out.mkdir()
    binary = Path(args.server).resolve()
    binary_hash = file_hash(binary)
    archive = LaionArchive.load(args.archive)
    evidence = {}
    for arm in ("ivf", "graph"):
        refs = archive.reference_queries(arm)
        visited = set.union(*(r[2] for r in refs))
        target = args.out / arm
        target.mkdir()
        layout, image, payload, digests = closure_image(target, archive.base, visited)
        report = {}
        with_retention = args.retention_replay or args.thermal_replay
        if args.thermal_replay:
            profiles = [Profile("operation_heat", 0, args.pool, top_power_uw=0),
                        Profile("upper_power", 0, args.pool, top_power_uw=5_000_000)]
        elif args.retention_replay:
            profiles = [Profile("isothermal", 0, args.pool, 85_000), Profile("heated", 0, args.pool, 95_000)]
        else:
            profiles = [Profile(0, 0), Profile(THRESHOLD, THRESHOLD)]
            if args.pool is not None:
                profiles.append(Profile("pool", THRESHOLD, args.pool))
        for profile in profiles:
            name, threshold, spares = profile.name, profile.threshold, profile.spares
            hot_mc = profile.prescribed_mc
            expect_refresh = bool(threshold or hot_mc == 95_000 or profile.top_power_uw)
            thermal_input = thermal_profile(target, profile, sample_ps) if args.thermal_replay else None
            assert file_hash(binary) == binary_hash
            with Media(str(binary), image, payload, threshold, pool=spares,
                       retention=RETENTION if with_retention else None, thermal_profile=thermal_input,
                       retention_lead_ps=args.retention_lead_ps) as media:
                if hot_mc is not None:
                    media.command(f"TEMP 0 1 {hot_mc}")
                    media.command(f"TEMP 1 1 {hot_mc}")
                if with_retention:
                    media.command(f"WAIT {IDLE_PS - 1}")
                    assert media.now == IDLE_PS
                    at_query_start = {**media.counts(), **media.retention_counts()}
                    if expect_refresh or not args.retention_lead_ps:
                        assert bool(at_query_start["notices"]) == expect_refresh
                if thermal_input:
                    thermal_start = read_thermal_layers(media, sample_ps)
                    if profile.top_power_uw:
                        assert thermal_start[1]["temp_mc"] >= 94_999 and thermal_start[0]["temp_mc"] >= 86_999
                        assert thermal_start[1]["temp_mc"] > thermal_start[0]["temp_mc"]
                    elif not at_query_start["notices"]:
                        assert all(abs(layer["temp_mc"] - 85_000) < 1e-5 for layer in thermal_start)
                origin = media.now
                queries_run = archive.replay(arm, media, layout, digests, refs)
                end = media.now
                if with_retention:
                    at_query_end = {**media.counts(), **media.retention_counts()}
                media.command("DRAIN")
                counts = media.counts()
                assert counts["inflight"] == 0
                if expect_refresh or not args.retention_lead_ps:
                    assert bool(counts["refreshes"]) == expect_refresh
                assert counts["copy_reads"] == counts["programs"] and counts["erases"] == counts["refreshes"]
                report[name] = dict(**queries_run, demand_senses=media.senses, page_requests=media.requests,
                                    digest_checked_pages=media.requests,
                                    demand_finish_ps=end,
                                    workload_origin_ps=origin, workload_duration_ps=end - origin,
                                    drain_ps=media.now - end, threshold=threshold, wear=media.wear(), **counts)
                if with_retention:
                    ret = media.retention_counts()
                    assert ret["retention_refreshes"] == counts["refreshes"] and not ret["disturb_refreshes"]
                    assert ret["notices"] == ret["retention_refreshes"] and not ret["both_refreshes"]
                    report[name]["retention"] = dict(hot_mc=hot_mc, reference_ps=RETENTION[0],
                                                     reference_mc=RETENTION[1], activation_mev=RETENTION[2],
                                                     at_query_start=at_query_start, at_query_end=at_query_end, **ret)
                    if args.retention_lead_ps is not None:
                        media.send("RET-LATE")
                        verb, committed, late, overrun = media.receive()
                        assert verb == "RET-LATE" and int(committed) == counts["refreshes"]
                        assert 0 <= int(late) <= int(committed) and bool(int(late)) == bool(int(overrun))
                        report[name]["retention"].update(lead_reference_ps=args.retention_lead_ps,
                            late_commits=int(late), max_overrun_reference_ps=int(overrun))
                if thermal_input:
                    layers = read_thermal_layers(media, sample_ps)
                    assert sum(layer["senses"] for layer in layers) == media.senses + counts["copy_senses"]
                    assert sum(layer["erases"] for layer in layers) == counts["erases"]
                    assert sum(layer["programs"] for layer in layers) == counts["programs"]
                    assert all(layer["senses"] > 0 for layer in layers)
                    assert all(layer["temp_mc"] > 85_000 for layer in layers)
                    if not args.retention_lead_ps:
                        # The cooler height remains below its eligibility age in this workload.
                        assert layers[0]["programs"] == 0 and layers[0]["erases"] == 0
                    report[name]["thermal"] = dict(profile_file=thermal_input.name, sample_ps=sample_ps,
                        sha256=file_hash(thermal_input), at_query_start=thermal_start, after_drain=layers)
                if spares:
                    inventory = media.inventory()
                    assert inventory["free"] == inventory["spares"] == spares * 4 and not inventory["reserved"]
                    report[name]["pool"] = inventory
        baseline = report[profiles[0].name]
        for profile in profiles[1:]:
            assert baseline["answers"] == report[profile.name]["answers"]
            assert baseline["frontier_path"] == report[profile.name]["frontier_path"]
        evidence[arm] = dict(profiles=report, pages=len(layout), distinct_nodes=len(visited),
                             image_sha256=file_hash(payload))
        (target / "results.json").write_text(json.dumps(evidence[arm], indent=2) + "\n")
        print(arm, len(layout), baseline["recall_at_10"],
              {name: (entry["refreshes"], entry["wear"]["max_erases"], entry["workload_duration_ps"])
               for name, entry in report.items()}, flush=True)
    assert file_hash(binary) == binary_hash
    result = dict(query_ids=QUERY_ORDER, queries_sha256=hash_bytes(archive.queries), binary_sha256=binary_hash,
                  candidates_file=str(archive.candidates_path.resolve()), candidates_sha256=hash_bytes(archive.candidates),
                  layout="two original vectors per page; union of reference pages compacted, sorted by original page",
                  ivf_candidate_selection="frozen native IVF-RaBitQ", graph_candidate_selection="online CPU beam search",
                  graph_beam=BEAM, graph_width=WIDTH, graph_rounds=ROUNDS, gpu_execution=False,
                  clock="simulated media and HBM service, no CPU/GPU search time", workloads=evidence)
    (args.out / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
