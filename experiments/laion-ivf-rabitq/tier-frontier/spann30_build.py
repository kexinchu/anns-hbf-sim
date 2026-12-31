"""Run the pinned SPTAG replica selector against all original FP16 rows in chunks."""

from pathlib import Path
import os
import subprocess
import numpy as np
from spann30_head import OUT, DATA
from spann_index import SPTAG


def compile_tool(name):
    H = Path(__file__).resolve().parent
    target = OUT / name
    src = H / f"spann30_{name}.cpp"
    boost = Path("build/tier-frontier/deps/usr").resolve()
    lib = boost / "lib/x86_64-linux-gnu"
    if not target.exists() or target.stat().st_mtime_ns < src.stat().st_mtime_ns:
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-I" + str(SPTAG / "AnnService"),
                "-I" + str(boost / "include"),
                src,
                SPTAG / "Release/libSPTAGLibStatic.a",
                SPTAG / "Release/libDistanceUtils.a",
                "-L" + str(lib),
                "-Wl,-rpath," + str(lib),
                "-lboost_thread",
                "-lboost_system",
                "-lboost_filesystem",
                "-lboost_serialization",
                "-lrt",
                "-o",
                target,
            ],
            check=True,
        )
    return target


def main():
    target = compile_tool("assign")
    heads = np.load(OUT / "heads.npy")
    ids = OUT / "heads.i32"
    heads.astype("<i4").tofile(ids)
    (OUT / "edges").mkdir(exist_ok=True)
    subprocess.run(
        [
            str(target),
            str(OUT / "index/HeadIndex"),
            str(DATA / "30m.f16"),
            str(ids),
            str(OUT / "edges"),
            os.environ.get("SPANN_THREADS", "10"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
