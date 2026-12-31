"""Matched LAION trace replay with actual CUDA scores driving second-stage reads."""
import argparse
import ctypes
import fcntl
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import cupy as cp
import numpy as np

from hbf_bench import pinned, validate_candidates
from run import DIM, HERE, K, check, native, recall

BATCH, CANDIDATES, CALIBRATION, SOURCE_START = 32, 32, 256, 128
PROBES, QD, PAGE_BYTES = 64, 8, 4096
CASES = ("wave", "rolling", "bank", "full", "half", "adaptive", "adaptive-peer")


def exact_scores(base, queries, ids):
    out = []
    for i in range(0, len(ids), BATCH):
        rows = ids[i:i + BATCH]
        delta = base[rows].astype("f8") - queries[i:i + len(rows), None, :]
        out.append(np.einsum("qrd,qrd->qr", delta, delta))
    return np.concatenate(out)


def exact_top(ids, scores):
    return np.take_along_axis(ids, np.lexsort((ids, scores), axis=1)[:, :K], axis=1)


def load(root):
    data = root / "data"
    base = np.load(data / "base.npy", mmap_mode="r")
    queries = np.load(data / "query.npy")[SOURCE_START:]
    gt = np.load(data / "truth.npy")[SOURCE_START:]
    archive = np.load(root / "b32-p64-r32.npz")
    ids, approx = archive["candidates"], archive["scores"]
    validate_candidates(ids, len(base))
    assert ids.shape == approx.shape == (896, CANDIDATES)
    assert len(queries) == len(gt) == len(ids) and np.isfinite(approx).all()
    return base, queries, gt, ids, approx


def prepare(root, out, data):
    base, queries, gt, ids, approx = data
    out.mkdir(parents=True, exist_ok=False)
    cal = exact_scores(base, queries[:CALIBRATION], ids[:CALIBRATION])
    # Round the observed calibration overestimate upward and leave 0.001 slack.
    margin = (np.ceil(max(0, (approx[:CALIBRATION, 16:] - cal[:, 16:]).max()) * 1000) + 1) / 1000
    assert margin > 0
    cal_kth = np.partition(cal[:, :16], K - 1, axis=1)[:, K - 1]
    cal_retry = approx[:CALIBRATION, 16:].min(axis=1) - margin <= cal_kth
    cal16 = exact_top(ids[:CALIBRATION, :16], cal[:, :16])
    cal32 = exact_top(ids[:CALIBRATION], cal)
    assert np.array_equal(cal16[~cal_retry], cal32[~cal_retry])
    queries, gt, ids = queries[CALIBRATION:], gt[CALIBRATION:], ids[CALIBRATION:]
    full = exact_scores(base, queries, ids)
    oracle = exact_top(ids, full)
    first = exact_top(ids[:, :16], full[:, :16])

    # Measure fresh same-configuration search service, and replay the saved IDs in all arms.
    lib = native(root / "native.so")
    stream = cp.cuda.Stream.null
    handle = ctypes.c_void_p()
    lock_path = root / "hbf-gpu.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        check(lib, lib.ivf_open(bytes(root / "data/ivf1024-rabitq7.bin"), stream.ptr,
                                ctypes.byref(handle)))
        try:
            gq = cp.empty((BATCH, DIM), "f4")
            gids = cp.empty((BATCH, CANDIDATES), "i8")
            scores = cp.empty(gids.shape, "f4")
            qhost = pinned(gq.shape, "f4")
            ihost = pinned(gids.shape, "i8")
            def timed_search(batch):
                qhost[:] = batch
                begin = perf_counter_ns()
                gq.set(qhost, stream=stream)
                check(lib, lib.ivf_search(handle, PROBES, BATCH, CANDIDATES, gq.data.ptr,
                                          gids.data.ptr, scores.data.ptr))
                gids.get(out=ihost, stream=stream, blocking=True)
                return (perf_counter_ns() - begin) * 1000
            for i in range(3):
                timed_search(data[1][i * BATCH:(i + 1) * BATCH])
            search = []
            for i in range(0, len(queries), BATCH):
                search.append(int(np.median([timed_search(queries[i:i + BATCH]) for _ in range(3)])))
        finally:
            stream.synchronize()
            lib.ivf_close(handle)
    np.savez(out / "inputs.npz", ids=ids, approx=data[4][CALIBRATION:], queries=queries, truth=gt,
             reference=oracle, search_ps=search, margin=margin)
    pages = np.unique(ids // 2)
    (out / "initial-pages.txt").write_text("".join(f"{p}\n" for p in pages))
    result = dict(calibration_query_rows=[SOURCE_START, SOURCE_START + CALIBRATION],
                  evaluation_query_rows=[SOURCE_START + CALIBRATION, SOURCE_START + 896],
                  margin=margin, margin_rule="calibration max positive score overestimate rounded up plus 0.001",
                  fixed16_recall=recall(first, gt), fixed32_recall=recall(oracle, gt),
                  fixed16_identical_to_fixed32=int(np.all(first == oracle, axis=1).sum()),
                  mean_gpu_search_us=float(np.mean(search) / 1e6),
                  calibration_escalated=int(cal_retry.sum()), initialized_pages=len(pages))
    (out / "input-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


class DeviceMedia:
    def __init__(self, process, trace):
        self.process, self.trace, self.now = process, trace, 0

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("unexpected media EOF, see media.stderr")
        return line.split()

    def command(self, command):
        self.send(command)
        label, tick = self.receive()
        assert label == command.split()[0] and int(tick) >= self.now
        self.now = int(tick)

    def read(self, requests, issuing, staging, batch, stage):
        if not requests:
            return dict(ps=0, senses=0, repeated=0, cross_batch=0, peak=0, bytes=0, requests=0)
        raw = " ".join(f"{p * PAGE_BYTES + (2048 if mask == 2 else 0)} "
                       f"{PAGE_BYTES if mask == 3 else 2048}" for p, mask in requests.items())
        self.send(f"READ {issuing} {len(requests)} {raw}")
        start = previous = self.now
        seen = set()
        for _ in requests:
            kind, address, size, tick = self.receive()
            address, size, tick = int(address), int(size), int(tick)
            page, offset = divmod(address, PAGE_BYTES)
            mask = 3 if size == PAGE_BYTES else 1 << (offset // 2048)
            assert kind == "PAGE" and tick >= previous and page not in seen and requests[page] == mask
            staging.deliver(page, mask)
            seen.add(page)
            previous = tick
            self.trace.write(json.dumps(dict(batch=batch, phase=stage, page=page, mask=mask,
                                             complete_ps=tick)) + "\n")
        kind, now, senses, repeated, cross_batch, peak = self.receive()
        self.now = int(now)
        assert kind == "READ" and self.now >= previous and int(peak) <= QD
        return dict(ps=self.now - start, senses=int(senses), repeated=int(repeated),
                    cross_batch=int(cross_batch), peak=int(peak),
                    bytes=sum(PAGE_BYTES if m == 3 else 2048 for m in requests.values()),
                    requests=len(requests))


class Staging:
    """Equal-capacity per-batch storage; only received halves become visible."""
    def __init__(self, base, batch_size=BATCH, candidates=CANDIDATES):
        self.base = base.reshape(-1, 2, DIM)
        self.payload = pinned((batch_size * candidates, 2, DIM), "f4")
        self.clear()

    def clear(self):
        self.slots, self.resident = {}, {}

    def plan(self, ids, policy, prefetch):
        requests = {}
        for i in ids.ravel():
            p, half = divmod(int(i), 2)
            require = 1 << half
            if not self.resident.get(p, 0) & require:
                requests[p] = requests.get(p, 0) | require
        if policy == "full":
            return dict.fromkeys(requests, 3)
        if policy == "adaptive":
            return {p: 3 if prefetch.get(p, 0) & (3 ^ mask) and p not in self.resident
                    else mask for p, mask in requests.items()}
        return requests

    def deliver(self, p, mask):
        slot = self.slots.setdefault(p, len(self.slots))
        for half in range(2):
            if mask & (1 << half):
                self.payload[slot, half] = self.base[p, half]
            elif not self.resident.get(p, 0) & (1 << half):
                self.payload[slot, half].fill(np.nan)
        self.resident[p] = self.resident.get(p, 0) | mask

    def offsets(self, ids):
        offsets = np.empty_like(ids)
        for j, i in enumerate(ids.ravel()):
            p, half = divmod(int(i), 2)
            if not self.resident.get(p, 0) & (1 << half):
                raise RuntimeError("candidate bytes unavailable")
            offsets.ravel()[j] = self.slots[p] * 2 + half
        return offsets


class Reranker:
    def __init__(self, root, stage, batch_size=BATCH, candidates=CANDIDATES):
        self.lock_path = root / "hbf-gpu.lock"
        self.data = cp.empty(stage.payload.shape, "f4")
        self.queries = cp.empty((batch_size, DIM), "f4")
        self.indices = cp.empty(batch_size * candidates, "i8")
        self.weights = cp.empty(batch_size * candidates, "f4")
        self.ids = cp.empty(batch_size * candidates, "i8")
        self.output = cp.empty((batch_size, K), "i8")
        self.prior = cp.empty(batch_size * 16, "f4")
        self.joined = cp.empty((batch_size, candidates), "f4")
        self.start, self.finish = cp.cuda.Event(), cp.cuda.Event()
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            code = cp.RawModule(code=(HERE / "rerank.cu").read_text())
            self.l2, self.top10 = code.get_function("candidate_l2"), code.get_function("candidate_top10")
            self.data[:1].fill(0)
            self.queries.fill(0)
            self.indices.fill(0)
            self.ids.fill(0)
            self.launch(batch_size, candidates, 1, False)
            cp.cuda.Stream.null.synchronize()

    def launch(self, n, r, pages, merge):
        weights = self.weights[:n * r]
        self.l2(((r + 7) // 8, n), (256,),
                (self.data, self.queries, self.indices, weights, np.int32(r), np.int32(pages * 2)))
        k_width = r
        if merge:
            self.joined[:n, :r] = self.prior[:n * r].reshape(n, r)
            self.joined[:n, r:] = weights.reshape(n, r)
            k_width = 2 * r
            weights = self.joined
        self.top10((n,), (k_width,), (self.ids, weights, self.output, np.int32(k_width)))
        return weights.reshape(-1, k_width)[:n]

    def run(self, stage, queries, ids, first=None, first_ids=None):
        n, r = ids.shape
        pos = stage.offsets(ids).ravel()
        pages = len(stage.slots)
        all_ids = ids if first is None else np.concatenate((first_ids, ids), axis=1)
        stream = cp.cuda.Stream.null
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # This transport is the sidecar proxy for the modeled HBF/HBM service.
            self.data[:pages].set(stage.payload[:pages], stream=stream)
            stream.synchronize()
            elapsed = []
            for _ in range(3):
                self.start.record(stream)
                self.queries[:n].set(queries, stream=stream)
                self.indices[:n * r].set(pos, stream=stream)
                self.ids[:all_ids.size].set(all_ids.ravel(), stream=stream)
                if first is not None:
                    self.prior[:first.size].set(first.ravel(), stream=stream)
                scores = self.launch(n, r, pages, first is not None)
                answers = self.output[:n].get(stream=stream)
                host_scores = scores.get(stream=stream)
                self.finish.record(stream)
                self.finish.synchronize()
                elapsed.append(round(cp.cuda.get_elapsed_time(self.start, self.finish) * 1e9))
        assert np.isfinite(host_scores).all()
        return answers, host_scores, int(np.median(elapsed))


def prefetch_mask(ids, approx, margin, conservative=False):
    # Before round one, only approximate scores and both candidate address sets are known.
    approx_kth = np.partition(approx[:, :16], K - 1, axis=1)[:, K - 1]
    plausible = approx[:, 16:] - margin <= approx_kth[:, None] + margin
    masks = {}
    tail = ids[:, 16:].ravel() if conservative else ids[:, 16:][plausible]
    for i in tail:
        p, half = divmod(int(i), 2)
        masks[p] = masks.get(p, 0) | (1 << half)
    return masks


def run_case(root, binary, out, case, base, batch_size=BATCH):
    with np.load(out / "inputs.npz") as archive:
        data = dict(archive)
    target = out / case
    policy = "adaptive" if case.startswith("adaptive") else case if case == "half" else "full"
    issuing = case if case in ("wave", "rolling", "bank") else "bank"
    feedback = case not in ("wave", "rolling", "bank")
    margin = float(data["margin"])
    ids, approximate, queries = data["ids"], data["approx"], data["queries"]
    candidates = ids.shape[1]
    if len(ids) % batch_size or len(data["search_ps"]) != len(ids) // batch_size:
        raise ValueError("candidate rows and search samples must cover the same complete batches")
    if candidates not in (16, 32, 64, 128, 256) or (feedback and candidates != 32):
        raise ValueError("invalid candidate count for replay policy")
    target.mkdir()
    s = Staging(base, batch_size, candidates)
    batches, answers, latencies = [], [], []
    with (target / "media.stderr").open("w") as err, (target / "receipts.jsonl").open("w") as trace:
        proc = subprocess.Popen([str(binary), str(out / "initial-pages.txt")], text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        try:
            media = DeviceMedia(proc, trace)
            assert media.receive() == ["READY", "8"]
            gpu = Reranker(root, s, batch_size, candidates)
            for batch, start in enumerate(range(0, len(ids), batch_size)):
                s.clear()
                media.command("BEGIN")
                arrival = media.now
                media.command(f"WAIT {data['search_ps'][batch]}")
                stop = start + batch_size
                q, cand, est = queries[start:stop], ids[start:stop], approximate[start:stop]
                initial = cand[:, :16] if feedback else cand
                pref = (prefetch_mask(cand, est, margin, conservative=case == "adaptive-peer")
                        if policy == "adaptive" else {})
                phase1 = media.read(s.plan(initial, policy, pref), issuing, s, batch, 1)
                result, scores, gpu1 = gpu.run(s, q, initial)
                media.command(f"WAIT {gpu1}")
                done = np.full(batch_size, media.now, dtype="i8")
                retry = np.zeros(batch_size, dtype=bool)
                phase2 = dict(ps=0, senses=0, repeated=0, cross_batch=0, peak=0, bytes=0, requests=0)
                gpu2 = 0
                if feedback:
                    kth = np.partition(scores, K - 1, axis=1)[:, K - 1]
                    retry = est[:, 16:].min(axis=1) - margin <= kth
                    if retry.any():
                        tail = cand[retry, 16:]
                        phase2 = media.read(s.plan(tail, policy, {}), issuing, s, batch, 2)
                        updated, _, gpu2 = gpu.run(s, q[retry], tail, scores[retry], initial[retry])
                        media.command(f"WAIT {gpu2}")
                        result[retry], done[retry] = updated, media.now
                answers.append(result)
                latencies.extend((done - arrival).tolist())
                batches.append(dict(batch=batch, elapsed_ps=media.now - arrival,
                                    escalated_indices=np.flatnonzero(retry).tolist(),
                                    search_ps=int(data["search_ps"][batch]), gpu1_ps=gpu1, gpu2_ps=gpu2,
                                    first=phase1, second=phase2))
                if (batch + 1) % max(5, 160 // batch_size) == 0:
                    print(f"{case} completed {batch + 1} batches", flush=True)
            media.send("QUIT")
            assert proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
            proc.stdin.close()
            proc.stdout.close()
    result = np.concatenate(answers)
    truth, reference = data["truth"], data["reference"]
    matches = int(np.all(np.sort(result, axis=1) == np.sort(reference, axis=1), axis=1).sum())
    media_rows = [b[key] for b in batches for key in ("first", "second")]
    summary = dict(case=case, queries=len(ids), batch=batch_size, candidates=candidates, qd=QD,
                   hardware_calibrated=False,
                   gpu_raw_page_budget_bytes=s.payload.nbytes,
                   qps=len(ids) * 1e12 / sum(b["elapsed_ps"] for b in batches),
                   p99_ms=float(np.quantile(latencies, .99, method="inverted_cdf") / 1e9),
                   p50_ms=float(np.quantile(latencies, .50, method="inverted_cdf") / 1e9),
                   mean_media_ms=sum(row["ps"] for row in media_rows) / (len(batches) * 1e9),
                   recall_at_10=recall(result, truth), identical_to_exact_fixed32=matches,
                   escalated_queries=sum(len(b["escalated_indices"]) for b in batches),
                   senses=sum(row["senses"] for row in media_rows),
                   repeated_senses_within_batch=sum(row["repeated"] for row in media_rows),
                   repeated_senses_from_prior_batches=sum(row["cross_batch"] for row in media_rows),
                   host_payload_bytes=sum(row["bytes"] for row in media_rows),
                   media_requests=sum(row["requests"] for row in media_rows), batches=batches,
                   arrival=f"serial batches of {batch_size}, all queries in a batch arrive together",
                   clock="common measured search plus modeled HBF/HBM plus actual staged CUDA reranking; excludes PCIe payload proxy")
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.save(target / "answers.npy", result)
    print(json.dumps({k: v for k, v in summary.items() if k != "batches"}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("case", choices=("prepare", *CASES))
    p.add_argument("--binary", type=Path)
    a = p.parse_args()
    root, target = a.root.resolve(), a.out.resolve()
    if a.case == "prepare":
        prepare(root, target, load(root))
    else:
        if a.binary is None:
            p.error("--binary required for replay")
        run_case(root, a.binary.resolve(), target, a.case,
                 np.load(root / "data/base.npy", mmap_mode="r"))


if __name__ == "__main__":
    main()
