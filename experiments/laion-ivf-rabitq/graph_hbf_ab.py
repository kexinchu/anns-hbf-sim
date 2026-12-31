"""LAION HBF graph/IVF comparison. GPU service and simulated memory use separate clocks."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import cupy as cp
import numpy as np

from hbf_bench import pinned, validate_candidates
from run import DIM, HERE, check, native, recall, stage

R = 256
FANOUT = 128
PAGES = 500_000
# At most 8,192 pages in one payload group, independent of arrival batch size.
PAYLOAD_QUERIES = 32
IVF_QUERIES = 256
INVALID = 0x7fffffff
EXPANDED = 1 << 30


def ivf_file_arrays(path):
    """Read the pinned IVFGPU::save format in list order."""
    buf = np.memmap(path, dtype="u1", mode="r")

    def view(offset, shape, dtype):
        return np.ndarray(shape, dtype=dtype, buffer=buf, offset=offset)

    rows, dim, num_lists, extra = map(int, view(0, 4, "<u8"))
    assert (rows, dim, num_lists) == (1_000_000, 512, 1024) and 0 <= extra <= 8
    n, lists = 1_000_000, 1024
    sizes = view(41, lists, "<u8")
    assert sizes.sum() == n and buf[8233] == 0
    rotation = view(8234, (DIM, DIM), "<f4")
    c_start = 8234 + DIM * DIM * 4
    centers = view(c_start, (lists, DIM), "<f4")
    s_start = c_start + lists * DIM * 4
    l_start = s_start + n * (64 + 12)
    long_bytes = DIM * extra // 8
    f_start = l_start + n * long_bytes
    i_start = f_start + n * 8
    end = i_start + n * 4
    assert buf[end:end + 4].tobytes() == b"RPR1"
    assert len(buf) == end + 12 + lists * DIM * 4
    ids = view(i_start, n, "<u4")
    assert np.array_equal(np.sort(ids), np.arange(n))
    return (sizes, ids, rotation, centers, view(s_start, (n, 16), "<u4"),
            view(l_start, (n, long_bytes), "u1"), view(f_start, (n, 2), "<f4"))


def ivf_arrays(path):
    """Read the frozen IVF codes in corpus ID order."""
    sizes, ids, rotation, centers, signs, codes, factors = ivf_file_arrays(path)
    assert codes.shape[1] == 384  # The graph decoder is specialized for 7-bit codes.
    order = np.argsort(ids)
    lists = len(sizes)
    assignments = np.repeat(np.arange(lists, dtype="u2"), sizes.astype("i8"))
    return rotation, centers, signs[order], codes[order], factors[order], assignments[order]


def media_model(path):
    fast = ctypes.CDLL(str(path.resolve()))
    fast.estimate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    fast.estimate.restype = ctypes.c_uint64
    fast.reset.argtypes = [ctypes.c_bool]
    fast.reset.restype = None
    fast.reset(True)
    return fast


PHYSICAL_SENSE_FIELDS = ('demand_senses', 'copy_senses', 'total_senses', 'peak_per_erase_epoch',
                   'epochs_reaching_x', 'epochs_exceeding_x', 'senses_above_x')


class Media:
    def __init__(self, binary, out, fast=None, sample=None, image=None, sample_all=False, ftl=None,
                 payload_image=None, ftl_pool=None, retention=None, thermal_profile=None, retention_lead=None,
                 disturb_headroom=False, thermal_io=None, ocp_single_stack=False):
        self.now = 0
        self.senses = self.requests = self.repeat = 0
        self.proc = None
        self.fast = fast
        self.sample = sample
        self.sample_all = sample_all
        self.sample_index = 0
        self.payload = payload_image is not None
        self.payload_pages = {}
        self.ftl_pool = ftl_pool
        self.retention = retention
        self.retention_lead = retention_lead
        self.thermal_profile = thermal_profile
        self.thermal_io = thermal_io
        if binary:
            image = image or out / "all-pages.txt"
            if not image.exists():
                image.write_text("".join(f"{page}\n" for page in range(PAGES)))
            command = [str(binary), str(image)]
            if ftl is not None:
                command.extend(["--ftl", *map(str, ftl)])
            if disturb_headroom:
                command.append("--disturb-headroom")
            if ocp_single_stack:
                command.append("--ocp-single-stack")
            if ftl_pool is not None:
                command.extend(["--pool", str(ftl_pool)])
            if retention is not None:
                command.extend(["--retention", *map(str, retention)])
            if retention_lead is not None:
                command.extend(["--retention-lead", str(retention_lead)])
            if thermal_profile:
                command.extend(["--thermal-profile", str(thermal_profile)])
            if thermal_io is not None:
                command.extend(["--thermal-io", *map(str, thermal_io)])
            env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
            if self.payload:
                env["HBF_PAYLOAD_IMAGE"] = str(payload_image)
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024, env=env)
            if self.receive() != ["READY", "8"]:
                raise RuntimeError("EventLab initialization failed")

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def receive(self):
        result = self.proc.stdout.readline().split()
        if not result:
            raise RuntimeError(f"EventLab stopped with status {self.proc.poll()}")
        return result

    def begin(self):
        self.senses = self.requests = self.repeat = 0
        if self.fast:
            self.fast.reset(False)
        if self.proc:
            self.send("BEGIN")
            kind, now = self.receive()
            assert kind == "BEGIN" and int(now) == self.now

    def close(self):
        if self.proc:
            self.send("QUIT")
            self.proc.stdin.close()
            assert not self.proc.stdout.read() and self.proc.wait(timeout=30) == 0
            self.proc.stdout.close()

    def physical_counts(self):
        self.send('RD-PHYS')
        kind, *fields = self.receive()
        assert kind == 'RD-PHYS' and len(fields) == len(PHYSICAL_SENSE_FIELDS)
        return dict(zip(PHYSICAL_SENSE_FIELDS, map(int, fields)))


    def thermal_io_counts(self):
        self.send("THERM-IO")
        kind, mode, *values = self.receive()
        names = ("live_trip", "latched_trip", "foreground", "copies", "delayed",
                 "total_gate_wait_ps", "max_gate_wait_ps", "pending")
        assert kind == "THERM-IO" and len(values) == len(names)
        return dict(mode=mode, **dict(zip(names, map(int, values))))

    def drain_ftl(self):
        self.send("DRAIN")
        kind, tick = self.receive()
        assert kind == "DRAIN" and int(tick) >= self.now
        self.send("FTL")
        kind, *values = self.receive()
        fields = ("refreshes", "copy_reads", "copy_programs", "copy_erases",
                  "copy_senses", "inflight")
        assert kind == "FTL" and len(values) == len(fields)
        result = dict(zip(fields, map(int, values)))
        assert result["inflight"] == 0
        self.send("WEAR")
        kind, blocks, erases, maximum = self.receive()
        assert kind == "WEAR"
        result["wear"] = dict(touched_blocks=int(blocks), total_erases=int(erases), max_erases=int(maximum))
        if self.retention is not None:
            self.send("RET")
            kind, notices, retention_done, disturb_done, both = self.receive()
            assert kind == "RET"
            result["retention"] = dict(parameters=self.retention, notices=int(notices),
                                       retention_refreshes=int(retention_done), disturb_refreshes=int(disturb_done),
                                       both_refreshes=int(both))
            self.send("RET-LATE")
            kind, copies, late, max_age_overrun = self.receive()
            assert kind == "RET-LATE" and int(copies) == result["refreshes"]
            result["retention"].update(lead_reference_ps=self.retention_lead or 0, late_copies=int(late),
                                       max_overrun_reference_ps=int(max_age_overrun))
        if self.thermal_profile:
            profile = self.thermal_profile.read_text()
            result["thermal_profile"] = profile
            result["thermal_layers"] = []
            for layer in range(int(profile.split()[1])):
                self.send(f"THERM {layer}")
                kind, number, at, temp, senses, programs, erases = self.receive()
                assert kind == "THERM" and int(number) == layer
                result["thermal_layers"].append(dict(sample_ps=int(at), temperature_mc=float(temp),
                                                     senses=int(senses), programs=int(programs), erases=int(erases)))
        if self.thermal_io is not None:
            result['thermal_io'] = self.thermal_io_counts()
        if self.ftl_pool is not None:
            self.send("POOL")
            kind, live, free, reserved, spares, logical, physical, padding = self.receive()
            assert kind == "POOL" and int(reserved) == 0 and int(free) == int(spares)
            result["pool"] = dict(live=int(live), free=int(free), spares=int(spares), logical_blocks=int(logical),
                                  physical_blocks=int(physical), padding=int(padding))
        return dict(result, drain_ps=int(tick) - self.now)

    def fetch(self, pages):
        self.requests += len(pages)
        self.payload_pages.clear()
        if self.sample is not None and len(pages):
            self.sample_index += 1
            if self.sample_all or self.sample_index in (1, 2, 5, 16, 38, 71, 137, 278, 495):
                self.sample.append(pages.copy())
        if self.fast and len(pages):
            counts = (ctypes.c_uint64 * 2)()
            pages = np.ascontiguousarray(pages, dtype="i4")
            elapsed = self.fast.estimate(pages.ctypes.data, len(pages), counts)
            self.senses += counts[0]
            self.repeat += counts[1]
            return elapsed
        if not self.proc or not len(pages):
            return 0
        before = self.now
        addresses = pages * 4096
        self.send(f"READ bank {len(addresses)} " + " ".join(f"{a} 4096" for a in addresses))
        received = set()
        for _ in pages:
            kind, a, size, ready, *contents = self.receive()
            address = int(a)
            assert kind == "PAGE" and size == "4096" and int(ready) > before and address not in received
            assert len(contents) == int(self.payload)
            received.add(address)
            if self.payload:
                data = bytes.fromhex(contents[0])
                assert len(data) == 4096 and address % 4096 == 0
                self.payload_pages[address // 4096] = np.frombuffer(data, dtype="<f4").reshape(2, DIM)
        kind, now, senses, repeat, _, peak = self.receive()
        assert kind == "READ" and 0 < int(peak) <= 8
        assert received == set(addresses.tolist())
        self.now = int(now)
        self.senses += int(senses)
        self.repeat += int(repeat)
        return self.now - before

    def wait(self, ps):
        if self.proc and ps:
            self.send(f"WAIT {ps}")
            kind, now = self.receive()
            assert kind == "WAIT" and int(now) == self.now + ps + 1
            self.now = int(now)


class Endpoint:
    def __init__(self, root, out, arm, b, probes, iterations, native_library=None, index_path=None,
                 candidates=R):
        if candidates not in (16, 64, 256) or (arm == "graph-exact" and candidates != R):
            raise ValueError("unsupported candidate count")
        self.candidates = candidates
        self.arm, self.b, self.probes, self.iterations = arm, b, probes, iterations
        self.stream = cp.cuda.Stream.null
        self.q = cp.empty((b, DIM), "f4")
        self.hq = pinned(self.q.shape, "f4")
        self.base = np.load(root / "data/base.npy", mmap_mode="r").reshape(PAGES, 2, DIM)
        self.physical_slots = None
        self.index = index_path or root / "data/ivf1024-rabitq7.bin"
        self.lib = None
        self.buffers = []
        if arm == "ivf":
            self.lib = native(native_library or root / "native.so")
            self.handle = ctypes.c_void_p()
            check(self.lib, self.lib.ivf_open(bytes(self.index), self.stream.ptr,
                                              ctypes.byref(self.handle)))
            self.ids = cp.empty((b, candidates), "i8")
            self.distance = cp.empty((b, candidates), "f4")
            self.index_bytes = self.index.stat().st_size
        else:
            walk = cp.RawModule(code=(HERE / "graph_walk.cu").read_text())
            self.buffers.append(walk)
            self.graph = cp.asarray(np.load(out / "graph.npy", mmap_mode="r"))
            self.index_bytes = self.graph.nbytes
            if arm == "graph-rabitq":
                self.rotation, self.centers, self.signs, self.codes, self.factors, self.lists = (
                    cp.asarray(x) for x in ivf_arrays(self.index))
                self.center_norms = cp.einsum("ij,ij->i", self.centers, self.centers)
                self.walk = walk.get_function("compressed_walk")
                self.ids = cp.empty((b, candidates), "i4")
                self.index_bytes += sum(x.nbytes for x in (
                    self.rotation, self.centers, self.signs, self.codes, self.factors, self.lists,
                    self.center_norms))
            else:
                self.frontier = walk.get_function("exact_frontier")
                self.merge = walk.get_function("exact_merge")
                self.seen = cp.empty((b, 8192), "i4")
                self.keys = cp.empty((b, candidates), "i4")
                self.beam_scores = cp.empty((b, candidates), "f4")
                self.next_ids = cp.empty((b, FANOUT), "i4")
                self.fresh = cp.empty((b, FANOUT), "f4")
                self.hnext = pinned(self.next_ids.shape, "i4")
        if arm != "graph-exact":
            self.hids = pinned(self.ids.shape, self.ids.dtype)
        raw = cp.RawModule(code=(HERE / "rerank.cu").read_text())
        self.buffers.append(raw)
        self.l2 = raw.get_function("candidate_l2")
        self.top10 = raw.get_function("candidate_top10")
        k = min(b, PAYLOAD_QUERIES)
        self.packed = pinned((k * candidates, 2, DIM), "f4")
        self.raw = cp.empty(self.packed.shape, "f4")
        self.offsets = cp.empty(k * candidates, "i8")
        self.hoffsets = pinned((k * candidates,), "i8")
        self.scores = cp.empty((k, candidates), "f4")
        self.rerank_ids = cp.empty((k, candidates), "i8")
        self.final = cp.empty((k, 10), "i8")
        self.hfinal = pinned(self.final.shape, "i8")
        self.start, self.end = cp.cuda.Event(), cp.cuda.Event()

    def close(self):
        self.stream.synchronize()
        if self.lib:
            self.lib.ivf_close(self.handle)

    def start_gpu(self):
        self.start.record(self.stream)

    def gpu_ps(self):
        self.end.record(self.stream)
        self.end.synchronize()
        return round(cp.cuda.get_elapsed_time(self.start, self.end) * 1e9)

    def upload(self, q, media):
        self.hq[:] = q
        self.start_gpu()
        self.q.set(self.hq, stream=self.stream)
        elapsed = self.gpu_ps()
        media.wait(elapsed)
        return elapsed

    def select(self, media):
        self.start_gpu()
        if self.arm == "ivf":
            for i in range(0, self.b, IVF_QUERIES):
                q = self.q[i:i + IVF_QUERIES]
                check(self.lib, self.lib.ivf_search(
                    self.handle, self.probes, len(q), self.candidates, q.data.ptr,
                    self.ids[i:].data.ptr, self.distance[i:].data.ptr))
        else:
            u = self.q @ self.rotation
            d = self.center_norms[None, :] - np.float32(2) * (u @ self.centers.T)
            # Omit the common squared-query norm. This leaves ranking unchanged.
            self.walk((self.b,), (512,), (self.graph, self.signs, self.codes, self.factors,
                                           self.lists, u, d, self.ids, np.int32(self.iterations),
                                           np.int32(self.candidates)))
        self.ids.get(out=self.hids, stream=self.stream, blocking=False)
        elapsed = self.gpu_ps()
        media.wait(elapsed)
        validate_candidates(self.hids, 1_000_000)
        return elapsed

    def gather(self, ids, media):
        valid = ids >= 0
        flat = ids[valid].astype("i8")
        if self.physical_slots is not None:
            flat = self.physical_slots[flat].astype("i8")
        offsets = np.full(ids.shape, -1, dtype="i8")
        pages, first, inverse = np.unique(flat // 2, return_index=True, return_inverse=True)
        order = np.argsort(first)
        pages = pages[order]
        offsets[valid] = np.argsort(order)[inverse] * 2 + flat % 2
        io = media.fetch(pages)
        # In payload mode scoring consumes the sectors that actually arrived.
        if media.payload:
            for i, page in enumerate(pages):
                self.packed[i] = media.payload_pages[int(page)]
        else:
            self.packed[:len(pages)] = self.base[pages]
        self.start_gpu()
        self.raw[:len(pages)].set(self.packed[:len(pages)], stream=self.stream)
        proxy = self.gpu_ps()
        k, r = ids.shape
        self.hoffsets[:k * r] = offsets.ravel()
        self.start_gpu()
        self.offsets[:k * r].set(self.hoffsets[:k * r], stream=self.stream)
        return io, proxy, len(pages)

    def rerank_group(self, start, media):
        ids = self.hids[start:start + PAYLOAD_QUERIES]
        k, r = ids.shape
        io, proxy, pages = self.gather(ids, media)
        self.rerank_ids[:k].set(np.asarray(ids, dtype="i8"), stream=self.stream)
        self.l2(((r + 7) // 8, k), (256,), (self.raw, self.q[start:], self.offsets,
                 self.scores, np.int32(r), np.int32(pages * 2)))
        self.top10((k,), (r,), (self.rerank_ids, self.scores, self.final, np.int32(r)))
        self.final[:k].get(out=self.hfinal[:k], stream=self.stream, blocking=False)
        gpu = self.gpu_ps()
        media.wait(gpu)
        return self.hfinal[:k], gpu, io, proxy

    def rerank(self, media):
        gpu = io = proxy = 0
        result = np.empty((self.b, 10), dtype="i8")
        for start in range(0, self.b, PAYLOAD_QUERIES):
            ids, exact_ps, read_ps, copy_ps = self.rerank_group(start, media)
            io += read_ps
            proxy += copy_ps
            gpu += exact_ps
            result[start:start + len(ids)] = ids
        return result, gpu, io, proxy

    def exact(self, media):
        gpu = io = proxy = references = 0
        for iteration in range(self.iterations):
            self.start_gpu()
            if iteration == 0:
                self.seen.fill(-1)
                self.keys.fill(INVALID)
                self.beam_scores.fill(cp.inf)
            self.frontier((self.b,), (512,), (self.graph, self.seen, self.keys,
                                              self.next_ids, np.int32(iteration)))
            self.next_ids.get(out=self.hnext, stream=self.stream, blocking=False)
            elapsed = self.gpu_ps()
            media.wait(elapsed)
            gpu += elapsed
            references += int(np.count_nonzero(self.hnext >= 0))
            for start in range(0, self.b, PAYLOAD_QUERIES):
                ids = self.hnext[start:start + PAYLOAD_QUERIES]
                k = len(ids)
                read_ps, copy_ps, pages = self.gather(ids, media)
                io += read_ps
                proxy += copy_ps
                self.l2(((FANOUT + 7) // 8, k), (256,),
                        (self.raw, self.q[start:], self.offsets, self.fresh[start:],
                         np.int32(FANOUT), np.int32(pages * 2)))
                elapsed = self.gpu_ps()
                media.wait(elapsed)
                gpu += elapsed
            self.start_gpu()
            self.merge((self.b,), (512,), (self.beam_scores, self.keys, self.fresh, self.next_ids))
            elapsed = self.gpu_ps()
            media.wait(elapsed)
            gpu += elapsed
        self.start_gpu()
        answer = (self.keys[:, :10] & (EXPANDED - 1)).get()
        elapsed = self.gpu_ps()
        gpu += elapsed
        media.wait(elapsed)
        return answer, gpu, io, proxy, references

    def batch(self, queries, media, candidate_only):
        media.begin()
        upload = self.upload(queries, media)
        if self.arm == "graph-exact":
            with stage("Dependent graph fetch and FP32 scoring"):
                answer, gpu, io, proxy, refs = self.exact(media)
            return answer, dict(search_ps=upload, exact_ps=gpu, media_ps=io,
                                proxy_ps=proxy, refs=refs)
        with stage("VRAM candidate search"):
            select = self.select(media)
        if candidate_only:
            return self.hids.copy(), dict(search_ps=upload + select)
        with stage("HBF fetch and GPU rerank"):
            answer, gpu, io, proxy = self.rerank(media)
        return answer, dict(search_ps=upload + select, exact_ps=gpu, media_ps=io,
                            proxy_ps=proxy, refs=self.b * self.candidates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=["graph-exact", "graph-rabitq", "ivf"])
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--probes", type=int, default=64)
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--binary", type=Path)
    p.add_argument("--ftl", nargs=6, type=int,
                   metavar=("THRESHOLD", "DIES_PER_CHANNEL", "CORE_LINKS", "SENSE_PS", "PROGRAM_PS", "ERASE_PS"))
    p.add_argument("--ftl-speed-grade", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--ocp-single-stack", action="store_true", help="validate all host-channel dies as one physical stack")
    p.add_argument("--disturb-headroom", action="store_true", help="reserve programmed-prefix copy senses inside the physical threshold")
    p.add_argument("--ftl-pool", type=int, help="shared spare blocks per die for --ftl")
    p.add_argument("--ftl-retention", type=int, nargs=3, metavar=("LIFETIME_PS", "REFERENCE_MC", "ACTIVATION_MEV"))
    p.add_argument("--retention-lead", type=int, help="start patrol this many equivalent ps before the horizon")
    p.add_argument("--thermal-profile", type=Path, help="physical layer map, RC parameters and NAND energies")
    p.add_argument("--thermal-io", type=int, nargs=6,
                   metavar=("RTT_MC", "LTT_MC", "STT_MC", "SHUTDOWN_MC", "GAP_PS", "TIMEOUT_PS"))
    p.add_argument("--initial-idle-ps", type=int, default=0, help="idle interval before measured queries")
    p.add_argument("--image", type=Path)
    p.add_argument("--payload-image", type=Path,
                   help="4 KiB vector pages in ascending order matching --image")
    p.add_argument("--native-library", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--label", default="")
    p.add_argument("--fast", type=Path)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--sample-all", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--candidate-only", action="store_true")
    a = p.parse_args()
    dataset = a.root / "data" if a.calibrate else a.out
    queries = np.load(dataset / "query.npy")[a.start:a.start + a.count]
    truth = np.load(dataset / "truth.npy")[a.start:a.start + a.count]
    assert len(queries) == a.count and a.count % a.batch == 0
    assert not (a.binary and a.fast)
    if a.ftl is not None and (not a.binary or a.fast or a.candidate_only):
        p.error("--ftl requires the full rolling page server and materialized payload reads")
    if a.ocp_single_stack and a.ftl is None:
        p.error("--ocp-single-stack requires --ftl")
    if a.disturb_headroom and (a.ftl is None or a.ftl[0] <= 0):
        p.error("--disturb-headroom requires --ftl with a positive threshold")
    if a.ftl_pool is not None and (a.ftl is None or not 1 <= a.ftl_pool <= 1024):
        p.error("--ftl-pool requires --ftl and between 1 and 1024 blocks per die")
    if a.ftl_retention is not None and a.ftl is None:
        p.error("--ftl-retention requires --ftl")
    if a.retention_lead is not None and (not a.ftl_retention or not 0 <= a.retention_lead < a.ftl_retention[0]):
        p.error("--retention-lead must be nonnegative and shorter than the configured lifetime")
    if a.thermal_profile is not None and (a.ftl_retention is None or not a.thermal_profile.is_file()):
        p.error("--thermal-profile requires a profile file and --ftl-retention")
    if a.thermal_io is not None and a.thermal_profile is None:
        p.error("--thermal-io requires --thermal-profile")
    if a.initial_idle_ps < 0 or a.initial_idle_ps and not a.ftl_retention:
        p.error("--initial-idle-ps requires retention and nonnegative picoseconds")
    if a.payload_image is not None and (a.ftl is None or a.image is None or not a.image.is_file()
                                       or not a.payload_image.is_file()):
        p.error("--payload-image requires --ftl and existing page-list and payload files")
    fast = media_model(a.fast) if a.fast else None
    samples = [] if a.sample or a.sample_all else None
    ftl_profile = [*a.ftl, a.ftl_speed_grade] if a.ftl is not None else None
    media = Media(a.binary, a.out, fast=fast, sample=samples, image=a.image,
                  sample_all=a.sample_all, ftl=ftl_profile, payload_image=a.payload_image, ftl_pool=a.ftl_pool,
                  retention=a.ftl_retention, thermal_profile=a.thermal_profile, retention_lead=a.retention_lead,
                  disturb_headroom=a.disturb_headroom, thermal_io=a.thermal_io, ocp_single_stack=a.ocp_single_stack)
    prefix = f"{a.arm}-b{a.batch}-i{a.iterations}-p{a.probes}-s{a.start}-n{a.count}"
    prefix += a.label
    if a.calibrate:
        prefix += "-cal"
    if a.candidate_only:
        prefix += "-candidates"
    elif not (a.binary or a.fast):
        prefix += "-gpu-only"
    lock = (a.root / "hbf-gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    endpoint = Endpoint(a.root, a.out, a.arm, a.batch, a.probes, a.iterations,
                        a.native_library, a.index)
    results, batches = [], []
    try:
        warm = np.resize(np.load(a.root / "data/query.npy")[:128], (a.batch, DIM))
        endpoint.batch(warm, Media(None, a.out), a.candidate_only)
        if a.initial_idle_ps:
            media.send(f"WAIT {a.initial_idle_ps - 1}")
            kind, now = media.receive()
            assert kind == "WAIT" and int(now) == a.initial_idle_ps
            media.now = int(now)
        if a.profile:
            cp.cuda.profiler.start()
        for start in range(0, a.count, a.batch):
            before = perf_counter_ns()
            with stage(f"{a.arm} batch {a.batch}"):
                ids, times = endpoint.batch(queries[start:start + a.batch], media, a.candidate_only)
            results.append(ids)
            batches.append(dict(times, pages=media.requests, senses=media.senses, repeat=media.repeat,
                                wall_ps=(perf_counter_ns() - before) * 1000))
            progress = max(a.batch, 128)
            if (start + a.batch) % progress == 0 or start + a.batch == a.count:
                print(f"{prefix} completed {start + a.batch}/{a.count}", flush=True)
        if a.profile:
            cp.cuda.profiler.stop()
        ids = np.concatenate(results)
        assert ((ids >= 0) & (ids < 1_000_000)).all()
        validate_candidates(ids, 1_000_000)
        np.save(a.out / f"{prefix}.npy", ids)
        if samples is not None:
            np.savez(a.out / f"{prefix}-pages.npz", *samples)
        report = dict(arm=a.arm, batch=a.batch, count=a.count, start=a.start, probes=a.probes,
                      iterations=a.iterations, index_bytes=endpoint.index_bytes,
                      payload_buffer_bytes=endpoint.raw.nbytes, recall_at_10=recall(ids, truth),
                      full_eventlab=bool(a.binary), reduced_eventlab_model=bool(a.fast),
                      candidates_only=a.candidate_only, byte_payload=media.payload, batches=batches)
        if ftl_profile is not None:
            fields = ("threshold", "dies_per_channel", "core_links_per_channel", "sense_ps",
                      "program_ps", "erase_ps", "speed_grade")
            report["ftl"] = dict(profile=dict(zip(fields, ftl_profile)), pool_blocks_per_die=a.ftl_pool,
                                 initial_idle_ps=a.initial_idle_ps, disturb_headroom=a.disturb_headroom, **media.drain_ftl())
            if a.ocp_single_stack:
                report["ftl"]["ocp_single_stack"] = True
            if a.thermal_io is not None:
                report["ftl"]["thermal_io"]["parameters"] = a.thermal_io
            if a.disturb_headroom:
                report["ftl"]["physical"] = media.physical_counts()
        (a.out / f"{prefix}.json").write_text(json.dumps(report) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "batches"}), flush=True)
    finally:
        endpoint.close()
        lock.close()
        media.close()


if __name__ == "__main__":
    main()
