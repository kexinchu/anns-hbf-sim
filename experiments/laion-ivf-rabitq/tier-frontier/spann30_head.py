"""Train one official SPANN BKT head on a disjoint-from-query, stratified LAION sample."""

import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from spann_index import SPTAG

OUT = Path("build/tier30/spann")
DATA = Path("build/laion-ivf/scale/data")
N = 30_000_000
D = 512
SAMPLE_N = 1_000_000


def main():
    idx = OUT / "index"
    idx.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(382021)
    sample = np.concatenate(
        [
            np.sort(
                rng.choice(
                    1_000_000, SAMPLE_N // 30 + int(s < SAMPLE_N % 30), replace=False
                )
            )
            + s * 1_000_000
            for s in range(30)
        ]
    ).astype("i4")
    np.save(OUT / "training_ids.npy", sample)
    raw = np.memmap(DATA / "30m.f16", "f2", "r", shape=(N, D))
    path = OUT / "training.sptag"
    if not path.exists():
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            f.write(struct.pack("<ii", len(sample), D))
            for off in range(0, len(sample), 8192):
                raw[sample[off : off + 8192]].astype("f4").tofile(f)
        tmp.replace(path)
    conf = (
        Path("build/tier-frontier/spann/build.ini")
        .read_text()
        .replace("build/tier-frontier/spann/base.sptag", str(path))
        .replace("build/tier-frontier/spann/index", str(idx))
        .replace("TmpDir=build/tier-frontier/spann", f"TmpDir={OUT}")
        .replace("[BuildSSDIndex]\nisExecute=true", "[BuildSSDIndex]\nisExecute=false")
    )
    (OUT / "build-head.ini").write_text(conf)
    selected = idx / "SPTAGHeadVectors.bin"
    saved_ids = OUT / "heads.npy"
    if not selected.exists() or not (
        saved_ids.exists() or (idx / "SPTAGHeadVectorIDs.bin").exists()
    ):
        # The outer SPANN wrapper can emit an empty graph in head-only mode.
        # Direct its final save to a separate directory from the valid inner BKT.
        wrapper = OUT / "wrapper"
        subprocess.run(
            [
                str(SPTAG / "Release/indexbuilder"),
                "-c",
                str(OUT / "build-head.ini"),
                "-d",
                "512",
                "-v",
                "Float",
                "-f",
                "DEFAULT",
                "-i",
                "FromFile",
                "-o",
                str(wrapper),
                "-a",
                "SPANN",
            ],
            check=True,
        )
    if saved_ids.exists():
        head_global = np.load(saved_ids)
        head_local = np.searchsorted(sample, head_global).astype("<u8")
        assert np.array_equal(sample[head_local], head_global)
        head_local.tofile(idx / "SPTAGHeadVectorIDs.bin")
    else:
        head_local = np.fromfile(idx / "SPTAGHeadVectorIDs.bin", "<u8")
        head_global = sample[head_local]
    assert np.unique(head_global).size == head_global.size and head_global.size > 0
    graph_path = idx / "HeadIndex/graph.bin"
    if (
        not graph_path.exists()
        or graph_path.stat().st_size != 8 + len(head_global) * 32 * 4
    ):
        # Native BKT mode takes exactly the same head training rows, parameters
        # and thread count as the inner graph in the SPANN build.
        bkt_conf = OUT / "bkt.ini"
        bkt_conf.write_text(
            "[Index]\nDistCalcMethod=L2\nNeighborhoodSize=32\nTPTNumber=8\nTPTLeafSize=1000\nMaxCheck=512\nMaxCheckForRefineGraph=256\nRefineIterations=2\nNumberOfThreads=8\n"
        )
        tmp = OUT / "bkt_build"
        tmp.mkdir(exist_ok=True)
        subprocess.run(
            [
                str(SPTAG / "Release/indexbuilder"),
                "-c",
                str(bkt_conf),
                "-d",
                "512",
                "-v",
                "Float",
                "-f",
                "DEFAULT",
                "-i",
                str(selected),
                "-o",
                str(tmp),
                "-a",
                "BKT",
            ],
            check=True,
        )
        g = np.memmap(tmp / "graph.bin", "<i4", "r")
        assert (
            tuple(g[:2]) == (len(head_global), 32)
            and g.size == 2 + len(head_global) * 32
        )
        folder = graph_path.parent
        folder.mkdir(exist_ok=True)
        for item in sorted(tmp.iterdir(), key=lambda f: f.name == "graph.bin"):
            os.replace(item, folder / item.name)
    with selected.open("rb") as f:
        count, dim = struct.unpack("<ii", f.read(8))
        assert (count, dim) == (len(head_global), D)
        for off in range(0, len(head_global), 2048):
            rows = head_global[off : off + 2048]
            assert np.array_equal(
                np.fromfile(f, "<f4", len(rows) * D).reshape(-1, D), raw[rows]
            )
    with (idx / "HeadIndex/vectors.bin").open("rb") as f:
        count, dim = struct.unpack("<ii", f.read(8))
        assert (count, dim) == (len(head_global), D)
    np.save(saved_ids, head_global)
    (OUT / "head.ready").write_text(str(count) + "\n")
    print(f"validated {len(head_local)} global head IDs", flush=True)


if __name__ == "__main__":
    main()
