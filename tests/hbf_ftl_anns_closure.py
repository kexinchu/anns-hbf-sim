"""CPU IVF and graph searches consume actual bytes returned through HBF refresh."""
import argparse
import heapq
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


PAGE = 4096
HALF = PAGE // 2
DIM = 16
K = 5
VECTOR = struct.Struct("<16i")
EDGES = struct.Struct("<8i")
SEEDS = (0, 15, 31)
CORE_LANES = (0, 1, 2, 3, 32, 33, 34, 35)


def page_for(node):
    return CORE_LANES[node % len(CORE_LANES)] + 64 * (node // len(CORE_LANES))


def distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def fixture(root):
    base = [tuple(100 + 12 * node + (node * j + j * j) % 7 for j in range(DIM)) for node in range(48)]
    graph = [tuple(n for delta in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= (n := i + delta) < len(base))
             for i in range(len(base))]
    layout = sorted((page_for(i), i) for i in range(len(base)))
    image = root / "pages.txt"
    image.write_text("".join(f"{p}\n" for p, _ in layout))
    payload = root / "payload.bin"
    with payload.open("wb") as stream:
        for _, node in layout:
            page = bytearray(PAGE)
            VECTOR.pack_into(page, 0, *base[node])
            edges = graph[node]
            EDGES.pack_into(page, HALF, *edges, *([-1] * (8 - len(edges))))
            # A nonzero canary in the last sector rejects accidental short copies.
            struct.pack_into("<Q", page, PAGE - 8, 0xAAFF012345678900 + node)
            stream.write(page)
    return base, graph, image, payload


class Media:
    frames = 8

    def __init__(self, binary, image, payload, threshold, fault=None, pool=None, retention=None, trace=None,
                 thermal_profile=None, nand_timing_ps=(2_720_000, 20_000_000, 100_000_000), retention_lead_ps=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
        self.payload = payload is not None
        if self.payload:
            env["HBF_PAYLOAD_IMAGE"] = str(payload)
        if fault is not None:
            env["HBF_PAYLOAD_FAULT_COPY_PAGE"] = str(fault)
        if trace is not None:
            env["HBF_FTL_TRACE"] = str(trace)
        command = [binary, str(image), "--ftl", str(threshold), "2", "2", *map(str, nand_timing_ps)]
        if pool is not None:
            command.extend(["--pool", str(pool)])
        if retention is not None:
            command.extend(["--retention", *map(str, retention)])
        if retention_lead_ps is not None:
            command.extend(["--retention-lead", str(retention_lead_ps)])
        if thermal_profile is not None:
            command.extend(["--thermal-profile", str(thermal_profile)])
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True,
        )
        assert self.receive() == ["READY", "8"]
        self.now = 0
        self.requests = self.senses = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.send("QUIT")
        else:
            self.process.kill()
        out, err = self.process.communicate(timeout=15)
        if exc_type is None:
            assert self.process.returncode == 0 and not out and not err, (out, err)

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def receive(self):
        parts = self.process.stdout.readline().split()
        if not parts:
            raise RuntimeError(f"HBF response ended: {self.process.stderr.read()}")
        return parts

    def command(self, name):
        self.send(name)
        kind, tick = self.receive()
        assert kind == name.split()[0] and int(tick) >= self.now
        self.now = int(tick)

    def counts(self):
        self.send("FTL")
        kind, *fields = self.receive()
        assert kind == "FTL" and len(fields) == 6
        return dict(zip(("refreshes", "copy_reads", "programs", "erases", "copy_senses", "inflight"), map(int, fields)))

    def inventory(self):
        self.send("POOL")
        kind, *fields = self.receive()
        assert kind == "POOL" and len(fields) == 7
        return dict(zip(("live", "free", "reserved", "spares", "logical_blocks", "physical_blocks", "padding"),
                        map(int, fields)))

    def retention_counts(self):
        self.send("RET")
        kind, *fields = self.receive()
        assert kind == "RET" and len(fields) == 4
        return dict(zip(("notices", "retention_refreshes", "disturb_refreshes", "both_refreshes"), map(int, fields)))

    def wear(self):
        self.send("WEAR")
        kind, *fields = self.receive()
        assert kind == "WEAR" and len(fields) == 3
        return dict(zip(("touched_blocks", "total_erases", "max_erases"), map(int, fields)))

    def page_generation(self, page):
        return self.mapping(page)[0]

    def mapping(self, page):
        self.send(f"MAP {page}")
        kind, got, *fields = self.receive()
        assert kind == "MAP" and int(got) == page and len(fields) == 6
        return tuple(map(int, fields))

    def fetch(self, nodes, offset, size):
        pages = self.fetch_pages([page_for(node) for node in nodes], offset, size)
        return {node: pages[page_for(node)] for node in nodes}

    def fetch_pages(self, logical_pages, offset, size):
        wanted = {page * PAGE + offset: page for page in logical_pages}
        assert len(wanted) == len(logical_pages) and wanted
        self.send(f"READ bank {len(wanted)} " + " ".join(f"{addr} {size}" for addr in wanted))
        pages, previous = {}, self.now
        for _ in logical_pages:
            kind, addr, got_size, tick, *data = self.receive()
            node = wanted.pop(int(addr))
            assert kind == "PAGE" and int(got_size) == size and int(tick) >= previous
            assert len(data) == int(self.payload)
            record = bytes.fromhex(data[0]) if self.payload else b""
            assert not self.payload or len(record) == size
            previous = int(tick)
            pages[node] = record
        kind, tick, senses, _, _, peak = self.receive()
        assert kind == "READ" and int(tick) == previous and 0 < int(peak) <= self.frames
        self.now = int(tick)
        self.requests += len(logical_pages)
        self.senses += int(senses)
        return pages


def ivf(media, query, centers, lists):
    selected = sorted(range(len(centers)), key=lambda c: (distance(centers[c], query), c))[:2]
    candidates = [node for c in selected for node in lists[c]]
    pages = media.fetch(candidates, 0, HALF)
    scored = [(distance(query, VECTOR.unpack_from(data)), node) for node, data in pages.items()]
    return sorted(scored)[:K], selected


def graph_search(media, query):
    candidates = SEEDS
    scores, neighbors, expanded = {}, {}, set()
    path = []
    for _ in range(13):
        if candidates:
            for node, data in media.fetch(candidates, 0, PAGE).items():
                assert struct.unpack_from("<Q", data, PAGE - 8)[0] == 0xAAFF012345678900 + node
                scores[node] = distance(query, VECTOR.unpack_from(data))
                neighbors[node] = tuple(x for x in EDGES.unpack_from(data, HALF) if x != -1)
        pool = heapq.nsmallest(12, ((score, node) for node, score in scores.items()))
        parents = tuple(node for _, node in pool if node not in expanded)[:2]
        if not parents:
            break
        path.append(parents)
        expanded.update(parents)
        candidates = tuple(sorted({n for parent in parents for n in neighbors[parent]} - scores.keys()))
    return sorted((score, node) for node, score in scores.items())[:K], path


def graph_reference(scores, neighbors):
    seen, expanded, path = set(SEEDS), set(), []
    for step in range(13):
        ordered = [i for _, i in sorted((scores[i], i) for i in seen)]
        parents = tuple(i for i in ordered[:12] if i not in expanded)[:2]
        if not parents:
            break
        path.append(parents)
        expanded.update(parents)
        if step != 12:
            seen.update(n for parent in parents for n in neighbors[parent])
    return sorted((scores[i], i) for i in seen)[:K], path


def refresh_overlap(binary, image, payload):
    gap_ps = 75_000_000
    observations = []
    for early in (False, True):
        with Media(binary, image, payload, 2) as media:
            media.fetch((0, 8), 0, HALF)
            assert media.counts()["inflight"] == 1 and media.page_generation(0) == 0
            start = media.now
            if early:
                media.command(f"WAIT {gap_ps}")
                assert media.page_generation(0) == 0
            wait_end = media.now
            data = media.fetch((0,), 0, HALF)[0]
            exposed_ps = media.now - wait_end
            if not early:
                media.command(f"WAIT {gap_ps}")
            elapsed_ps = media.now - start
            observations.append(dict(exposed_read_ps=exposed_ps, elapsed_ps=elapsed_ps))
            assert media.page_generation(0) == 1 and media.counts()["refreshes"] == 1
            assert VECTOR.unpack_from(data)[0] == 100
    serial, overlap = observations
    # Moving the fixed wait covers exactly that much of the same in-flight
    # maintenance job. WAIT itself has a one-tick boundary in either order.
    assert serial["exposed_read_ps"] - overlap["exposed_read_ps"] == gap_ps + 1
    assert serial["elapsed_ps"] - overlap["elapsed_ps"] == gap_ps + 1
    return dict(wait_ps=gap_ps, serialized=serial, overlap=overlap)


def check_shared_spares(binary, image, payload, base):
    cycles = 8
    results = {}
    for spares in (None, 3):
        with Media(binary, image, payload, 2, pool=spares) as media:
            before = media.wear()
            assert before == dict(touched_blocks=8, total_erases=8, max_erases=1)
            visited = set()
            for generation in range(cycles):
                old = media.mapping(0)
                visited.add(old[1:5])
                pages = media.fetch((0, 8), 0, 64)
                assert all(VECTOR.unpack(pages[i]) == base[i] for i in pages)
                assert media.mapping(0) == old and old[0] == generation
                if spares:
                    inventory = media.inventory()
                    assert (inventory["live"], inventory["free"], inventory["reserved"]) == (8, 11, 1)
                    assert (inventory["spares"], inventory["logical_blocks"], inventory["physical_blocks"],
                            inventory["padding"]) == (12, 2048, 2112, 52)
                media.command("DRAIN")
            end = media.counts()
            wear = media.wear()
            assert end["refreshes"] == end["erases"] == cycles and wear["total_erases"] == before["total_erases"] + cycles
            assert len(visited) == (4 if spares else 2)
            assert wear["max_erases"] == (3 if spares else 5)
            results["pooled" if spares else "fixed"] = dict(**wear, hot_destinations=len(visited))

    # One spare shared by two live blocks on one die. Two other dies can copy
    # concurrently, but no reserved destination is writable by a second owner.
    with Media(binary, image, payload, 2, pool=1) as media:
        nodes = (0, 8, 2, 10, 1, 9, 4, 12)
        original = {i: media.mapping(page_for(i)) for i in nodes[::2]}
        for generation in (1, 2, 3):
            pages = media.fetch(nodes, 0, 64)
            assert all(VECTOR.unpack(pages[i]) == base[i] for i in nodes)
            occupied = media.inventory()
            assert occupied["reserved"] > 0 and occupied["free"] + occupied["reserved"] == 4
            media.command("DRAIN")
            mapping = {i: media.mapping(page_for(i)) for i in nodes[::2]}
            assert all(v[0] == generation and v[1:3] == original[i][1:3] for i, v in mapping.items())
            assert len({v[1:5] for v in mapping.values()}) == len(mapping)
            assert media.inventory()["free"] == 4
        assert media.counts()["refreshes"] == 12
    return results


def check_sector_clock(binary, image, payload):
    def run(source):
        with Media(binary, image, source, 2) as media:
            media.fetch((0, 8), 0, 64)
            timing = [media.now]
            media.command("DRAIN")
            timing.append(media.now)
            assert media.page_generation(0) == 1
            raw = media.fetch((8,), PAGE - 64, 64)[8]
            if source is not None:
                assert struct.unpack_from("<Q", raw, 56)[0] == 0xAAFF012345678908
            timing.append(media.now)
            return timing, media.counts()

    assert run(payload) == run(None)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
    for bad in ("READ bank 1 4032 128", "READ bank 1 1 64", "READ bank 1 0 0"):
        result = subprocess.run(
            [binary, str(image), "--ftl", "0", "2", "2", "2720000", "20000000", "100000000"],
            input=bad + "\n", text=True, capture_output=True, env=env, timeout=10,
        )
        assert result.returncode != 0 and "bad or repeated phase request" in result.stderr
        assert result.stdout.splitlines() == ["READY 8"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, edges, image, payload = fixture(root)
        centers = [base[i] for i in (5, 17, 29, 41)]
        lists = [[i for i, vector in enumerate(base)
                  if min((distance(center, vector), j) for j, center in enumerate(centers))[1] == c]
                 for c in range(len(centers))]
        owner = {node: c for c, nodes in enumerate(lists) for node in nodes}
        queries = [base[i] for i in (0, 19, 47, 0)]
        report = {}
        for arm in ("ivf", "graph"):
            cases = {}
            for threshold in (0, 2):
                with Media(args.server, image, payload, threshold) as media:
                    # Prime two distinct pages in one physical block. The second
                    # read schedules refresh and the explicit drain finishes it.
                    media.fetch((0, 8), 0, HALF)
                    media.command("DRAIN")
                    assert media.page_generation(0) == bool(threshold)
                    # The second half comes from the upper sectors of the live
                    # generation, including its canary in the last sector.
                    upper = media.fetch((8,), HALF, HALF)[8]
                    assert EDGES.unpack_from(upper)[:len(edges[8])] == edges[8]
                    assert struct.unpack_from("<Q", upper, HALF - 8)[0] == 0xAAFF012345678908
                    cold = media.now
                    answers, paths, recall, response_ps = [], [], [], []
                    for query in queries:
                        start = media.now
                        scores = [distance(query, x) for x in base]
                        truth = {i for _, i in sorted((s, i) for i, s in enumerate(scores))[:K]}
                        if arm == "ivf":
                            found, path = ivf(media, query, centers, lists)
                            expected_lists = sorted(range(len(centers)), key=lambda c: (distance(query, centers[c]), c))[:2]
                            assert path == expected_lists
                            expected = sorted((s, i) for i, s in enumerate(scores) if owner[i] in expected_lists)[:K]
                        else:
                            found, path = graph_search(media, query)
                            expected, expected_path = graph_reference(scores, edges)
                            assert path == expected_path
                        assert found == expected, (arm, threshold, found, expected)
                        answers.append(found)
                        paths.append(path)
                        recall.append(len(truth & {i for _, i in found}) / K)
                        response_ps.append(media.now - start)
                    demand_finish = media.now
                    media.command("DRAIN")
                    counts = media.counts()
                    assert bool(counts["refreshes"]) == bool(threshold) and not counts["inflight"]
                    assert counts["programs"] == counts["copy_reads"] and counts["erases"] == counts["refreshes"]
                    cases[threshold] = dict(answers=answers, paths=paths, recall=recall, response_ps=response_ps,
                                            demand_ps=demand_finish - cold, drain_ps=media.now - demand_finish,
                                            requests=media.requests, demand_senses=media.senses, **counts)
            assert cases[0]["answers"] == cases[2]["answers"] and cases[0]["paths"] == cases[2]["paths"]
            # The negative changes one sector on the copy path. Search must see
            # the resulting change after the new generation becomes visible.
            with Media(args.server, image, payload, 2, fault=page_for(0)) as media:
                clean = media.fetch((0, 8), 0, HALF)[0]
                assert VECTOR.unpack_from(clean) == base[0]
                media.command("DRAIN")
                assert media.page_generation(0) == 1
                actual, _ = (ivf(media, queries[0], centers, lists) if arm == "ivf"
                             else graph_search(media, queries[0]))
                assert actual != cases[2]["answers"][0] and all(i != 0 for _, i in actual)
            report[arm] = dict(cases=cases, migrated_sector_corruption_detected=True)
        overlap = refresh_overlap(args.server, image, payload)
        check_sector_clock(args.server, image, payload)
        wear = check_shared_spares(args.server, image, payload, base)
    result = dict(queries=len(queries), vectors=len(base), top_k=K, payload_bytes=True,
                  cpu_reference=True, hardware_calibrated=False, workloads=report, refresh_overlap=overlap,
                  payload_and_symbolic_sector_clocks_identical=True, refresh_pool=wear)
    if args.out:
        with args.out.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    for arm, item in report.items():
        print(arm, [(t, c["recall"], c["refreshes"], c["demand_ps"]) for t, c in item["cases"].items()])


if __name__ == "__main__":
    main()
