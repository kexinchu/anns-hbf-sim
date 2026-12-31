"""Sweep W1 full-page read sense time and page credits on E029's measured batches."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import replay

FULL = ("host", "native_host", "device")
SENSE_TIMES = (5, 20, 80)
DEPTHS = (128, 512, 20000)


def load_inputs(gpu, baseline):
    with (gpu/"batches.csv").open() as f:
        inputs = list(csv.DictReader(f))
    traces = replay.read_archives(gpu, inputs)
    manifest = json.loads((baseline/"replay_manifest.json").read_text())
    digests = {Path(p).name: h for p, h in manifest["sha256"].items()}
    for path in [*(gpu/file for file in ("batches.csv", "pages.npz", "summary.json")),
                 *(replay.CONTROLLER/file for file in ("media.cpp", "media.py"))]:
        replay.require(replay.sha(path) == digests[path.name], f"replay input differs: {path}")
    with (baseline/"replay_batches.csv").open() as f:
        reference = {int(row["trace_index"]): row for row in csv.DictReader(f)}
    rows = []
    for src in inputs:
        if src["policy"] not in FULL:
            continue
        trace_id = int(src["trace_index"])
        ref = reference[trace_id]
        replay.require(all(src[k] == ref[k] for k in ("pass", "batch", "policy", "nq")) and
                       replay.stages(src).sum() == int(ref["software_ticks"]), "unpaired software clock")
        pages = {}
        for kind in ("code", "raw"):
            flat, _, off = traces[kind]
            lo, hi = off[trace_id:trace_id+2]
            replay.require(hi-lo == int(ref[kind+"_pages"]), "wave page count changed")
            pages[kind] = flat[lo:hi].tobytes()
        rows.append((ref, pages))
    replay.require(rows and {x[0]["policy"] for x in rows} == set(FULL), "missing full-page arm")
    return rows


def configured_controller(path, sense, qd):
    # Compile the original source with exactly two integer constants changed in a
    # private copy. Fail if the declaration changes, rather than patching the scheduler.
    path.mkdir()
    src = (replay.CONTROLLER/"media.cpp").read_text()
    for old, new in (("QD = 20000,", f"QD = {qd},"),
                     ("Sense = 60000,", f"Sense = {sense * replay.TICKS_US},")):
        replay.require(src.count(old) == 1, f"controller declaration changed: {old}")
        src = src.replace(old, new)
    (path/"media.cpp").write_text(src)
    spec = importlib.util.spec_from_file_location("sweep_media", replay.CONTROLLER/"media.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE = mod.BUILD = path
    mod.lib()
    return mod


def simulate(rows, mod, sense, qd):
    @lru_cache(maxsize=None)
    def wave(buf):
        pages = np.frombuffer(buf, dtype="<i4")
        if not len(pages):
            return 0, 0
        trace = mod.prepare([[0.]], [[None]], [[pages]])
        result = mod.isolate(trace, prefetch=False)
        service, _, stats = trace.single[False, 2**30]
        st = stats[0]
        replay.require(result["no_tail"] and st.media == service[0] and st.returns == len(pages)
                       and st.max_out == min(len(pages), qd), "inconsistent controller metrics")
        return int(service[0]), st.max_out

    output = []
    for ref, pages in rows:
        code, code_qd = wave(pages["code"])
        raw, raw_qd = wave(pages["raw"])
        rec = dict(sense_us=sense, qd=qd, policy=ref["policy"],
                   **{k: int(ref[k]) for k in ("pass", "batch", "trace_index", "nq", "software_ticks")},
                   code_ticks=code, raw_ticks=raw, active_ticks=code+raw,
                   service_ticks=code+raw+int(ref["software_ticks"]), peak_qd=max(code_qd, raw_qd))
        if sense == 20 and qd == 20000:
            for key in ("code_ticks", "raw_ticks", "active_ticks", "service_ticks", "peak_qd"):
                replay.require(rec[key] == int(ref[key]), f"default mismatch in {key} at {ref['trace_index']}")
        output.append(rec)
    return output


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for rep in (r["pass"], "all"):
            groups[r["sense_us"], r["qd"], r["policy"], rep].append(r)
    out = []
    for (sense, qd, policy, rep), samples in groups.items():
        ticks = np.array([[r[k] for k in ("service_ticks", "active_ticks", "code_ticks", "raw_ticks")]
                          for r in samples], np.int64)
        n = sum(r["nq"] for r in samples)
        us = ticks / replay.TICKS_US
        total, active = ticks.sum(axis=0)[:2]
        out.append(dict(sense_us=sense, qd=qd, policy=policy, **{"pass":rep}, batches=len(samples), queries=n,
                        qps=n*1e6*replay.TICKS_US/total, inflight_pct=100*active/total,
                        mean_service_us=us[:,0].mean(), p99_service_us=np.percentile(us[:,0],99),
                        mean_media_wait_us=us[:,1].mean(), p99_media_wait_us=np.percentile(us[:,1],99),
                        mean_code_wait_us=us[:,2].mean(), mean_raw_wait_us=us[:,3].mean(),
                        peak_qd=max(r["peak_qd"] for r in samples)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gpu_raw", type=Path)
    ap.add_argument("replay_raw", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = ("sensitivity_batches.csv", "sensitivity_summary.csv", "sensitivity_manifest.json")
    replay.require(not any((a.out/f).exists() for f in names), "refusing to overwrite sensitivity run")
    rows = load_inputs(a.gpu_raw, a.replay_raw)
    output, variants = [], []
    with TemporaryDirectory(prefix="e029-sweep-") as tmp:
        for sense in SENSE_TIMES:
            for qd in DEPTHS:
                path = Path(tmp)/f"{sense}-{qd}"
                mod = configured_controller(path, sense, qd)
                output.extend(simulate(rows, mod, sense, qd))
                variants.append(dict(sense_us=sense, qd=qd, cpp_sha256=replay.sha(path/"media.cpp"),
                                     so_sha256=replay.sha(path/"physical.so")))
    summary = summarize(output)
    replay.write_csv(a.out/names[0], output)
    replay.write_csv(a.out/names[1], summary)
    files = [Path(__file__), Path(replay.__file__), replay.CONTROLLER/"media.cpp", replay.CONTROLLER/"media.py",
             a.gpu_raw/"batches.csv", a.gpu_raw/"pages.npz", a.replay_raw/"replay_batches.csv",
             a.replay_raw/"replay_manifest.json"]
    meta = dict(full_page_bytes=4096, channels=16, units=20000, channel_GBs=192, tick_ns="1/3",
                batch_queries=4, window_batches=1, default_exact_checked_rows=len(rows), variants=variants,
                sha256={str(p):replay.sha(p) for p in files})
    (a.out/names[2]).write_text(json.dumps(meta, indent=2)+"\n")
    print(f"{len(variants)} configurations, {len(rows)} exact default-point batch checks")


if __name__ == "__main__":
    main()
