"""Audit the E037 headline results from saved inputs and native counters. No simulator."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
GROUPS = "cube cold16 hot16 cold32 hot32 threshold contrast service media sk".split()
PIN = "0c9f7ba37e7c00161a320b29b360548cff31ede31865f9906e5405382575caf3"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def published(name):
    path = HERE / "public" / name
    manifest = path.with_name("manifest.json")
    assert digest(manifest.read_bytes()) == PIN
    assert digest(path.read_bytes()) == load(manifest)[name]["sha256"]
    return list(csv.DictReader(path.read_text().splitlines()))


def raw(group):
    folder = RESULTS / (group + ("-002" if group == "full188" else "-001"))
    meta = load(folder / "run.json")
    assert meta["status"] == "completed" and meta["exit_code"] == 0, group
    assert meta["source_versions"]["binary"] == "0ad9cc87f50207a5a970bd024c006cba031f90d747551cae3b28a05ba39c04a4"
    return folder / "raw"


def parse(data):
    rows = data.splitlines()
    c, s = json.loads(rows[0]), json.loads(rows[-1])
    assert c["kind"] == "config" and s["kind"] == "summary"
    assert c["capacity_bytes"] == c["channels"] * 2**35
    assert c["mode"] == "burst" and s["drained"] == 1
    assert s["elapsed_ps"] == s["last_response_ps"] >= s["max_link_ps"]
    assert s["beats"] * 64 == s["useful_bytes"]
    assert s["requests"] == s["commands"] == s["senses"] + s["cache_hits"]
    assert s["peak_port"] <= c["port_ids"] and s["peak_accepted"] <= c["mocs"]
    assert s["peak_sensing"] <= c["arbitration_banks"]
    assert s["core_busy_ps"] == s["senses"] * ((4096000 + c["core_bytes_ns"]-1)//c["core_bytes_ns"])
    return c, s


def records(group):
    path = raw(group)
    cases = {}
    for row in map(json.loads, (path / "cases.jsonl").read_text().splitlines()):
        name = row["name"]
        assert row["returncode"] == 0 and name not in cases
        def get(ext, key):
            data = gzip.decompress((path / f"{name}.{ext}.gz").read_bytes())
            assert digest(data) == row[key + "_sha256"], name
            return data
        trace = get("tsv", "input").splitlines()
        c, s = parse(get("jsonl", "output"))
        n = len(trace)
        assert n == row["n"] == s["requests"]
        assert s["useful_bytes"] == n * row["beats"] * 64
        assert all(q.endswith(f' 0 {row["beats"]}'.encode()) for q in trace)
        if c["warm"]:
            assert s["senses"] == 0 and len(set(trace)) == c["warmed_pages"]
        else:
            assert s["senses"] == n == len(set(trace))
        cases[name] = (c, s, row["input_sha256"])
    return cases


def full(s):
    return s["useful_bytes"] / s["elapsed_ps"]  # B/ps = decimal TB/s


def slope(a, b):
    return (b["useful_bytes"]-a["useful_bytes"]) / (b["elapsed_ps"]-a["elapsed_ps"])


def audit():
    data = {g: records(g) for g in GROUPS}
    report = {"units": "B/ps = TB/s, decimal", "cube": {}, "crossing": {}, "ablations": {},
              "tR_us": {}, "public": {}}
    for rate in (188, 192):
        for arm, tag in (("cold", "cold"), ("warm", "hot")):
            points = []
            for size in (1, 2, 16, 32):
                group = "cube" if size < 16 else f"{tag}{size}"
                c, s, _ = data[group][f"{arm}-{rate}-{size}"]
                assert c["channels"] == 16 and c["link_rate"] == rate and c["tr_ps"] == 2000000
                assert c["planes"] == 8 and c["serial_bank"] == 0 and c["sk_stages"] == 1
                assert c["cores"] == 2 and c["core_bytes_ns"] == c["port_ids"] == 128
                assert s["useful_bytes"] == size * 16 * 2**20
                assert s["max_link_ps"] == (size*256)*((4096000+rate-1)//rate)
                assert s["elapsed_ps"]-s["max_link_ps"] == (126163 if c["warm"] else 2160063)
                points.append(s)
            report["cube"][f"{arm}-{rate}"] = {
                "full_by_MiB_per_module": dict(zip((1, 2, 16, 32), map(full, points))),
                "delta_1_2": slope(*points[:2]), "delta_16_32": slope(*points[2:])}
        if rate == 188:
            extra = records("full188")
            rows = report["cube"]["cold-188"]
            pair = []
            for size in (128,160):
                c,s,_ = extra[f"cold-188-{size}"]
                expected = data["cold32"]["cold-188-32"][0]
                assert c == dict(expected,initialized_pages=size*4096)
                assert s["requests"] == size*4096 and s["useful_bytes"] == size*16*2**20
                assert s["peak_sensing"] == s["peak_qd"] == 2048
                assert s["peak_port"] == 128 and s["decodes"] == s["senses"]
                assert s["max_link_ps"] == size*256*21788
                assert s["elapsed_ps"] >= 2160063+s["max_link_ps"]
                rows["full_by_MiB_per_module"][size] = full(s)
                pair.append(s)
            rows["delta_128_160"] = slope(*pair)
        # This crossing is specific to the recorded, uniformly supplied read stream.
        margin = 65536 - 3*((4096000+rate-1)//rate)
        threshold = (2160063*3 + margin-1)//margin
        for n in (threshold-1, threshold):
            c, s, _ = data["threshold"][f"critical-{rate}-{n}"]
            assert c["channels"] == (16 if rate == 192 else 1)
            assert s["requests"] == n*c["channels"]
            assert (65536*n >= 3*s["elapsed_ps"]) == (n == threshold)
            report["crossing"][f"{rate}-{n}"] = dict(channels_run=c["channels"], full=full(s),
                                                     symmetric_x16=65536*n/s["elapsed_ps"])
    for arm, ref in (("cold", 3.0719), ("port16", .478), ("aligned", .524),
                     ("tsv32", 1.006), ("strict", None)):
        rows = data["contrast" if arm == "aligned" else "sk"]
        pair = [rows[f"{arm}-192-{i}"] for i in (1, 2)]
        a, b = [r[1] for r in pair]
        assert all(c["channels"] == 16 and c["link_rate"] == 192 for c, _, _ in pair)
        if arm != "aligned":
            assert all(item[2] == data["cube"][f"cold-192-{i}"][2] for i,item in enumerate(pair, 1))
        delta = slope(a, b)
        report["ablations"][arm] = dict(delta=delta, paper=ref, pct=100*(delta/ref-1) if ref else None,
            peak_senses=b["peak_sensing"], peak_port=b["peak_port"],
            mean_core_wait_ns=b["core_wait_ps"]/b["senses"]/1000)
    independent, serialized = [data["contrast"][f"bank8-{i}"] for i in range(2)]
    assert independent[2] == serialized[2]
    for k in ("cache_bytes", "capacity_bytes", "planes", "cores", "banks", "dies", "port_ids"):
        assert independent[0][k] == serialized[0][k]
    assert independent[1]["peak_sensing"] == 8 and serialized[1]["peak_sensing"] == 1
    assert independent[1]["elapsed_ps"] < serialized[1]["elapsed_ps"]
    report["same_bank_8_pages_us"] = [r[1]["elapsed_ps"]/1e6 for r in (independent, serialized)]
    p = raw("slow")
    controls = load(p / "cases.json")
    for t in (2, 3, 4, 20):
        points = []
        for i in (1, 2):
            c, s, sha = data["cube"][f"cold-192-{i}"]
            if t != 2:
                label = f"tr{t}-{i}"
                r = controls[label]
                result = (p / f"{label}.jsonl").read_bytes()
                assert r["returncode"] == 0 and sha == r["input_sha256"] and digest(result) == r["sha256"]
                cfg, s = parse(result)
                assert cfg == dict(c, tr_ps=t*10**6)
            assert s["senses"] == s["requests"] == i*4096
            assert s["peak_port"] == 128 and s["peak_sensing"] == 2048
            assert s["elapsed_ps"]*2048 >= s["senses"]*(t*10**6+181397)
            points.append(s)
        report["tR_us"][t] = dict(full_2=full(points[1]), delta_1_2=slope(*points),
            sense_ceiling=2048*4096/(t*10**6), port_ceiling=2048*4096/(t*10**6+181397))
    service, media = published("external_summary.csv"), published("media_saturation.csv")
    assert len(service) == len(data["service"]) == 8 and len(media) == len(data["media"]) == 9
    spans, rates, increments = [], [], {}
    for row in service:
        c, s, _ = data["service"][row["name"]]
        assert s["senses"] == 64 and s["useful_bytes"] == 262144
        spans.append(abs(s["elapsed_ps"] / (1000*float(row["hbf_span_ns"])) - 1))
        if row["tr_us"] == "1":
            later = data["service"][row["name"].replace("_t1_", "_t15_")][1]
            delta = (later["elapsed_ps"]-s["elapsed_ps"])/1e6
            assert delta == 14*(64//c["channels"] if row["arrival"] == "burst" else 1)
            increments[row["name"]] = delta
    for row in media:
        c, s, _ = data["media"][row["name"]]
        assert s["peak_sensing"] == int(row["peak_active"]) and s["senses"] == int(row["array_reads"])
        rates.append(abs(s["senses"]*4096000/s["elapsed_ps"]/float(row["array_bandwidth_gbs"]) - 1))
    report["public"] = dict(delta_us=increments, max_abs_span_pct=max(spans)*100,
                             max_abs_array_pct=max(rates)*100, peaks_matched=len(rates))
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. Assertions must be active.")
    print(json.dumps(audit(), indent=2))
