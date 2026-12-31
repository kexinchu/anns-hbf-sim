"""Measure paired native IVF requests and replay their causal timestamps on one HBF clock."""
import argparse
from collections import defaultdict
import fcntl
import json
import hashlib
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream30"))
sys.path.insert(0, str(HERE.parent / "cube_scale"))
import media
import workload
from bench import Bench
from direct_fixture import HostPages
from experiment import arrivals
from phase_trace import SyncTrace
from run import recall
from spill import Spill
from stages import AddressCapture, Monitor

DATA = Path("build/laion-ivf/scale/data")
OUT = Path("build/delta30/online")
ARMS = ("native", "delta")
BATCH = 4


class AuditPages:
    """Serve missing audit pages from the full corpus when a boundary tie changes an ID."""
    def __init__(self, fixture, corpus):
        self.fixture, self.corpus = fixture, corpus

    def __getitem__(self, pages):
        index = np.searchsorted(self.fixture.pages, pages)
        known = self.fixture.pages[np.minimum(index, len(self.fixture.pages) - 1)] == pages
        if known.all():
            return self.fixture.data[index]
        result = np.empty((len(pages), *self.corpus.shape[1:]), self.corpus.dtype)
        result[known] = self.fixture.data[index[known]]
        result[~known] = self.corpus[pages[~known]]
        return result


class Endpoint:
    def __init__(self, audit=False, kernel_options=None):
        from kernel import NativeDelta
        self.kernel_options = dict(kernel_options or {})
        self.publisher = NativeDelta(batch=BATCH, audit=audit, **self.kernel_options)
        self.bench = b = Spill(30, library=self.publisher.library)
        self.full = (b.ext, b.raw)
        b.params = {"fixed": (480, 256)}
        b.freeze_short(480)
        self.fixture = (HostPages("cold"), HostPages("raw"))
        b.ext, b.raw = self.fixture
        b.stream = SyncTrace(b.stream)
        b.hbf = AddressCapture()
        self.gold = np.load(workload.STRICT / "30m.strict.answers.npy")
        self.recall = recall(self.gold, b.truth[256:])
        _, _, _, self.cold, self.raw, _ = workload.canonical(BATCH)

    def execute(self, row, arm):
        b = self.bench
        s = 256 + int(row) * BATCH
        b.stream.stamps.clear()
        b.hbf.calls.clear()
        begin = clock()
        self.publisher.begin(arm == "delta")
        _, answer, _, _ = b.request(s, BATCH, "hbf-256")
        end = clock()
        cold0, cold1, raw0, raw1 = b.stream.stamps
        phase = np.array([cold0-begin, raw0-cold1, end-raw1], dtype="i8")
        assert min(phase) > 0
        cold, raw = b.hbf.calls
        assert np.array_equal(cold, self.cold[row]) and np.array_equal(raw, self.raw[row])
        assert np.array_equal(answer, self.gold[s-256:s-256+BATCH])
        if arm == "delta":
            publish_read_begin = clock()
            pages, stamp = self.publisher.end()
            publish_read_ns = clock() - publish_read_begin
            pages = np.asarray(pages, dtype="i4")
            since = np.asarray(stamp, dtype="i8") - begin
            assert len(pages) == len(since) and len(np.unique(pages)) == len(pages)
            assert np.all((pages >= workload.BASE + workload.HOT // 8) &
                          (pages < workload.BASE + 30_000_000 // 8))
            if len(since) and (min(since) < 0 or max(since) > phase[0]):
                raise ValueError(f"GPU timestamp outside candidate scan: {since.min()}, {since.max()}, {phase[0]}")
            order = np.argsort(since, kind="stable")
            return phase, pages[order], since[order], publish_read_ns
        return phase, np.empty(0, "i4"), np.empty(0, "i8"), 0

    def audit(self):
        b = self.bench
        short, final = b.shorttrace, b.frozen_final
        del b.shorttrace, b.frozen_final
        b.ext, b.raw = (AuditPages(f, c) for f, c in zip(self.fixture, self.full))
        native_search, spill_search = Bench.search, b.search
        outputs = defaultdict(list)
        original_arm = ""
        def short_search(ep, *args):
            ids, scores = native_search(ep, *args)
            outputs[original_arm + "_short_ids"].append(ids.get())
            outputs[original_arm + "_short_scores"].append(scores.get())
            return ids, scores
        def long_search(*args):
            ids, scores = spill_search(*args)
            outputs[original_arm + "_long_ids"].append(ids.get())
            outputs[original_arm + "_long_scores"].append(scores.get())
            return ids, scores
        Bench.search, b.search = short_search, long_search
        try:
            for row in range(1024 // BATCH):
                for original_arm in (ARMS if row % 2 == 0 else ARMS[::-1]):
                    b.stream.stamps.clear()
                    b.hbf.calls.clear()
                    self.publisher.begin(original_arm == "delta")
                    _, top, _, _ = b.request(256 + row * BATCH, BATCH, "hbf-256")
                    outputs[original_arm + "_top10"].append(top)
                    if original_arm == "delta":
                        self.publisher.end()
                        for key in ("pid", "page", "score"):
                            outputs["hint_" + key].append(self.publisher.last[key].copy())
                        outputs["hint_qid"].append(256 + row * BATCH + self.publisher.slots // 512)
                        outputs["hint_ticket"].append(self.publisher.slots % 512)
        finally:
            Bench.search, b.search = native_search, spill_search
            b.shorttrace, b.frozen_final = short, final
            b.ext, b.raw = self.fixture
        return {**{k: np.concatenate(v) for k, v in outputs.items()}, "qid": np.arange(256, 1280),
                "hint_gate": self.publisher.gate}


def pack(records, rows, endpoint):
    # Use the GPU's original timestamps: coalesce only simultaneous doorbells. Padding
    # stages occur before the cold demand barrier and have zero work and no addresses.
    stamps = [np.unique(rec[2], return_index=True) for rec in records]
    width = max(len(s) for s, _ in stamps) + 3
    n = len(rows)
    gpu = np.zeros((n, width), "f8")
    spec_offset = np.full((n, width, 2), -1, "i8")
    need_offset = np.empty((n, width, 2), "i8")
    physical, spec, need = [], [], []
    n_spec, n_need = 0, 0
    for j, (rec, row, (times, idx)) in enumerate(zip(records, rows, stamps)):
        phase, hint, _, _ = rec
        cold, raw = endpoint.cold[row], endpoint.raw[row]
        found = np.unique(np.concatenate((hint, cold, raw)))
        physical.append(found)
        spec.append(np.searchsorted(found, hint).astype("i4"))
        need.append(np.searchsorted(found, np.r_[cold, raw]).astype("i4"))
        count = len(times)
        if count:
            gpu[j, :count] = np.diff(np.r_[0, times]) / 1e6
            spec_offset[j, :count, 0] = n_spec + idx
            spec_offset[j, :count, 1] = n_spec + np.r_[idx[1:], len(hint)]
        n_spec += len(hint)
        gpu[j, -3:] = phase / 1e6
        if count:
            gpu[j, -3] -= times[-1] / 1e6
        need_offset[j] = n_need
        n_need += len(cold)
        need_offset[j, -3, 1] = n_need
        need_offset[j, -2] = (n_need, n_need + len(raw))
        n_need += len(raw)
        need_offset[j, -1] = n_need
    return media.packed_trace(gpu, np.concatenate(physical), np.r_[0, np.cumsum([len(p) for p in physical])],
                              np.concatenate(spec), spec_offset, np.concatenate(need), need_offset,
                              incremental=True)


def simulate(records, rows, arrival, ep, arm):
    d = pack(records, rows, ep)
    budget = int(max(d.page_union_per_row))
    assert budget * 4096 <= ep.bench.stage.nbytes
    groups = np.arange(len(rows), dtype="i4")
    met = media.run(d, arrival, groups, 1, prefetch=(arm == "delta"), fast=False,
                    page_budget=budget, per_group=True)
    trace = met.pop("groups")
    done = met.pop("done_ms")
    drain = met.pop("drain_ms")
    start = np.maximum(arrival[:, -1], np.r_[0, done[:-1]])
    phase = np.stack([x[0] for x in records]) / 1e6
    service = done - start
    exposed = service - phase.sum(axis=1)
    assert np.max(np.abs(exposed - trace["cold_stall_ms"] - trace["raw_stall_ms"])) < 1.e-4
    cut = int(.2 * len(rows))
    output = dict(trace, done_ms=done, drain_ms=drain, service_ms=service, exposed_hbf_ms=exposed,
                  scan_and_plan_ms=phase[:, 0], refine_and_plan_ms=phase[:, 1], exact_ms=phase[:, 2],
                  hint_count=np.array([len(x[1]) for x in records]),
                  read_telemetry_us=np.array([x[3] / 1.e3 for x in records]),
                  first_hint_since_start_ms=np.array([x[2][0] / 1e6 if len(x[2]) else 0. for x in records]),
                  last_hint_since_start_ms=np.array([x[2][-1] / 1e6 if len(x[2]) else 0. for x in records]))
    met.update(batch=BATCH, slots=1, recall=ep.recall, peak_gib=ep.bench.peak/(1<<30),
               physical_page_budget=budget, first_measured_batch=cut)
    for label, values in output.items():
        if label not in ("done_ms", "drain_ms"):
            met[label+"_per_batch"] = np.mean(values[cut:])
    assert met["raw_spec_issued"] == 0 and met["cold_queued_cancelled"] == 0
    assert met["cold_spec_issued"] == met["cold_need_cached"] + met["cold_need_inflight"] + met["cold_spec_waste"]
    for label in ("cold_spec_waste","cold_spec_issued","cold_need_miss","cold_need_cached",
                  "cold_need_inflight","cold_demand_issued","raw_demand_issued"):
        met[label+"_per_q"] = met[label] / met["measured_queries"]
    output["hint_page_ids"] = np.concatenate([x[1] for x in records])
    output["hint_since_start_ns"] = np.concatenate([x[2] for x in records])
    output["hint_offsets"] = np.r_[0, np.cumsum(output["hint_count"])]
    return met, {arm+"_"+label: np.asarray(val) for label, val in output.items()}


def paired(ep, rate, seed, seconds, monitor, mark):
    arrival, rows = arrivals(BATCH, rate, seed, 1024//BATCH, seconds)
    ep.publisher.calibrate_clock()
    arms = {name: [] for name in ARMS}
    for j, row in enumerate(rows):
        for arm in ARMS if (j+(seed==84519))%2==0 else ARMS[::-1]:
            arms[arm].append(ep.execute(row, arm))
        if j % 128 == 0:
            if any(other for _,other in monitor.samples[mark:]):
                return None
            ep.bench.memory()
    payload = dict(arrival_ms=arrival, rows=rows)
    metrics = {}
    for arm in ARMS:
        m, data = simulate(arms[arm], rows, arrival, ep, arm)
        m.update(arm=arm, offered_qps=rate, seed=seed, seconds=seconds,
                 clock_calibration_width_us=ep.publisher.clock_width_ns/1.e3,
                 clock_offset_ns=ep.publisher.offset_ns, gate=ep.publisher.gate,
                 kernel_options=ep.kernel_options,
                 kernel_source_sha256=hashlib.sha256((HERE/"kernel_publish.cuh").read_bytes()).hexdigest())
        metrics[arm] = m
        payload.update(data)
    return metrics, payload


def save_arrays(path, payload):
    part = path.with_suffix(".part")
    with part.open("wb") as dst:
        np.savez_compressed(dst, **payload)
    part.replace(path)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates",type=int,nargs="+",default=[750,700,775,725])
    parser.add_argument("--seeds",type=int,nargs="+",default=[12933,84519])
    parser.add_argument("--seconds",type=float,default=8.)
    parser.add_argument("--audit-unforced",action="store_true")
    parser.add_argument("--kernel-options",type=json.loads,default={})
    parser.add_argument("--out",type=Path,default=OUT)
    opt = parser.parse_args()
    OUT = opt.out
    OUT.mkdir(exist_ok=True,parents=True)
    with (DATA / "30m.gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor = Monitor()
        try:
            monitor.wait_idle()
            audit = opt.audit_unforced and not (OUT/"unforced.npz").exists()
            ep = Endpoint(audit=audit, kernel_options=opt.kernel_options)
            ep.publisher.calibrate_clock()
            for row in range(8):
                for arm in ARMS:
                    ep.execute(row, arm)
            if audit:
                mark=len(monitor.samples)
                result=ep.audit()
                if any(other for _,other in monitor.samples[mark:]):
                    print("dropping shared audit window and releasing device",flush=True)
                    raise SystemExit(75)
                save_arrays(OUT/"unforced.npz", result)
                print("wrote unforced.npz",flush=True)
                from kernel import NativeDelta
                gate = ep.publisher.gate
                ep.publisher.close()
                ep.publisher = NativeDelta(batch=BATCH, gate=gate, **ep.kernel_options)
                # Warm the performance specialization after the diagnostic-only fields are removed.
                for row in range(4):
                    for arm in ARMS:
                        ep.execute(row, arm)
            for rate in opt.rates:
                for seed in opt.seeds:
                    stem=OUT/f"pair.b{BATCH}.r{rate}.s{seed}.{opt.seconds:g}s"
                    if Path(str(stem)+".npz").exists():
                        continue
                    mark=len(monitor.samples)
                    result=paired(ep, rate, seed, opt.seconds, monitor, mark)
                    if result is None or any(other for _,other in monitor.samples[mark:]):
                        print("dropping shared GPU window and releasing device",flush=True)
                        raise SystemExit(75)
                    metric, payload = result
                    for a, m in metric.items():
                        m["gpu_checks"]=len(monitor.samples)-mark
                        path = Path(str(stem)+f".{a}.json")
                        path.write_text(json.dumps(m,default=lambda v:v.item(),indent=2))
                        print(path.name,round(m["completed_qps"],2),round(m["mean_ms"],3),m["passed"],flush=True)
                    save_arrays(Path(str(stem)+".npz"), payload)
        finally:
            monitor.finish()


if __name__ == "__main__":
    main()
