"""E046/T164. Regenerate missing screenshot settings under record.py's GPU lock.

Protocol: archived 855c727:experiments/E028_recall-qps-30m/code/gap_collect.py.
Only the reviewed local native binary, inputs and postprocessors are used.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from trace_bang import GRAPH, FIG, DATA, QUERIES, extract, digest

PORT = FIG.parents[1]
DEPTHS = [76, 38, 110, 44, 145, 58]
E028 = "855c7278813cad1db339f9152c86c15ef8f03d51:experiments/E028_recall-qps-30m"
IMAGE = GRAPH / "graph.f16.pages"


def write_fixture(path):
    # Byte-identical partial mirror. Missing pages fall back to the full graph.
    groups = []
    for cut in sorted(GRAPH.glob("test*.m2.cuts")):
        parents = np.fromfile(cut, "<i8").reshape(-1, 7)[:, 3:]
        groups.append(np.unique(parents[parents >= 0] // 3))
    pages = np.unique(np.concatenate(groups)).tolist()
    assert IMAGE.stat().st_size == 40_960_000_000
    with IMAGE.open("rb") as source, path.open("xb") as target:
        src, dst = source.fileno(), target.fileno()
        os.ftruncate(dst, IMAGE.stat().st_size)
        os.posix_fadvise(src, 0, 0, os.POSIX_FADV_RANDOM)

        def copy(part):
            for page in part:
                off = page * 4096
                payload = os.pread(src, 4096, off)
                assert len(payload) == 4096 and int.from_bytes(payload[1024:1028], "little") == 64
                if os.pwrite(dst, payload, off) != 4096:
                    raise IOError("incomplete fixture page")

        mid = len(pages) // 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(copy, (pages[:mid], pages[mid:])))
    with path.open("rb") as a, IMAGE.open("rb") as b:
        for page in pages[::max(1, len(pages) // 1024)]:
            assert os.pread(a.fileno(), 4096, page * 4096) == os.pread(b.fileno(), 4096, page * 4096)
    print(f"{len(pages)} physical pages in temporary mirror", flush=True)


def main(raw):
    assert __debug__
    deadline = time.monotonic() + 285
    cases = raw / "native"
    cases.mkdir()
    traces = raw / "traces"
    traces.mkdir()
    query = GRAPH / "test.queries"
    q = np.load(DATA / "graph-v1/query.npy", mmap_mode="r")[:QUERIES]
    gt = np.load(DATA / "scale/data/30m.gt.npy", mmap_mode="r")[256:1280]
    assert query.read_bytes() == np.asarray(q.shape, "<u4").tobytes() + q.tobytes()
    fixed = {str(s): digest(s) for s in (query, GRAPH / "bang", GRAPH / "bang.cu", GRAPH / "adapter.cuh",
             GRAPH / "laion_disk_metadata.bin", GRAPH / "laion_pq_pivots.bin", PORT / "graph/driver.cpp",
             PORT / "graph30/analyze.py", PORT / "graph30/timeline.py")}
    fixed["query_1024_c_order"] = hashlib.sha256(q.tobytes()).hexdigest()
    fixed["gt_256_to_1279_c_order"] = hashlib.sha256(gt.tobytes()).hexdigest()
    frozen = subprocess.check_output(["git", "show", E028 + "/analysis/run-points.csv"])
    (raw / "original-run-points.csv").write_bytes(frozen)
    assert set(map(int, re.findall(r"^BANG,PQ128,L=(\d+),.*bang-001", frozen.decode(), flags=re.M))) == set(DEPTHS)
    manifest = dict(sha256=fixed, grid=DEPTHS, source=E028, OMP_NUM_THREADS=2,
                    libraries=subprocess.check_output(["ldd", GRAPH / "bang"], text=True))
    for p in (IMAGE, GRAPH / "laion_pq_compressed.bin"):
        manifest[str(p)] = dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
    (raw / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sys.path.insert(0, str((PORT / "graph30").resolve()))
    import analyze
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="e046-bang-") as tmp:
        path = Path(tmp) / "graph.fixture"
        write_fixture(path)
        env = dict(os.environ, BANG_HBF_IMAGE=str(IMAGE), BANG_HBF_FIXTURE_CACHE=str(path), OMP_NUM_THREADS="2")
        for rep, depths in enumerate((DEPTHS, DEPTHS[::-1])):
            for depth in depths:
                stem = cases / f"test.L{depth}.r{rep}.m2"
                busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                                "--format=csv,noheader"], text=True).strip()
                if busy:
                    raise RuntimeError("unexpected external compute process " + busy)
                with Path(str(stem) + ".log").open("x") as f:
                    subprocess.run([GRAPH / "bang", GRAPH / "laion", query, stem, str(depth), "1024", "2"],
                                   env=env, stdout=f, stderr=subprocess.STDOUT, check=True,
                                   timeout=max(0, deadline - time.monotonic()))
                Path(str(stem) + ".ok").touch(exist_ok=False)
                print("finished native", rep, depth, flush=True)

        # Native audit reproduces FP64 cutoff verification plus old summary
        # diagnostics. No old page service fields are taken by extract().
        def mapped_path(name, *args, **kwargs):
            if str(name) == "/dev/shm/anns-hbf-laion30.fixture":
                return path
            return Path(name, *args, **kwargs)

        analyze.Path = mapped_path
        analyze.ROOT = cases
        for ok in sorted(cases.glob("*.m2.ok")):
            info = analyze.parse(ok, check=True)
            depth, rep = info["L"], info["repeat"]
            sources = fixed.copy()
            t = extract(ok.with_suffix(""), info["setting"], gt, sources)
            t["sources_sha256"] = json.dumps(sources, sort_keys=True)
            with (traces / f"bang_pq128_l{depth:03d}_r{rep}.npz").open("xb") as f:
                np.savez(f, **t)
            print("verified", depth, rep, info["recall"], len(t["pages"]), len(t["batch"]),
                  info["gpu_ms"], info["exact_fp64_max_excess"], flush=True)
    assert len(list(traces.glob("*.npz"))) == 12


if __name__ == "__main__":
    main(Path(sys.argv[1]))
