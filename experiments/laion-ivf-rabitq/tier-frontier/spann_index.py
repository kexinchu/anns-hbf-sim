"""Build the paper-era SPTAG SPANN index and convert each exact posting to FP16 for HBF.

From the repository root, in the project's Python environment:
    python spann_index.py builder
    python spann_index.py build
    python spann_index.py convert

The C++ build needs CMake, OpenMP and Boost including its unit-test component.
Set CMAKE_PREFIX_PATH or BOOST_ROOT if Boost is installed outside system paths.
"""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np

ROOT = Path("build/tier-frontier/spann")
INDEX = ROOT / "index"
SPTAG = Path("build/tier-frontier/upstream/SPANN-2022")
BASE = Path("build/laion-ivf/data/base.npy")
DIM = 512
PAGE = 4096
RECORD = np.dtype([("id", "<i4"), ("x", "<f2", DIM)])


def builder():
    rev = "6529a77c3875d325d55e6812f57ab5dd6116e49a"
    if not SPTAG.exists():
        SPTAG.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git","init",str(SPTAG)],check=True)
        subprocess.run(["git","-C",str(SPTAG),"fetch","--depth=1",
                        "https://github.com/microsoft/SPTAG.git",rev],check=True)
        subprocess.run(["git","-C",str(SPTAG),"checkout","--detach","FETCH_HEAD"],check=True)
    if subprocess.check_output(["git","-C",str(SPTAG),"rev-parse","HEAD"],text=True).strip()!=rev:
        raise ValueError("Unexpected SPTAG revision")
    for rel, include in [("Core/Common/BKTree.h","mutex"),("Helper/ConcurrentSet.h","mutex"),
                         ("Helper/DiskIO.h","cstdint")]:
        path = SPTAG / "AnnService/inc" / rel
        src = path.read_text()
        header = f"#include <{include}>"
        if header not in src:
            path.write_text(header+"\n"+src)
    build_dir = ROOT.parent / "spann-build"
    cmake = shutil.which("cmake") or str(Path(".venv/bin/cmake"))
    cmd = [cmake,"-S",str(SPTAG),"-B",str(build_dir),"-DCMAKE_POLICY_VERSION_MINIMUM=3.10",
           "-DBoost_NO_BOOST_CMAKE=ON"]
    if "BOOST_ROOT" in os.environ:
        cmd.extend(["-DBOOST_ROOT="+os.environ["BOOST_ROOT"],
                    "-DBOOST_LIBRARYDIR="+os.environ["BOOST_ROOT"]+"/lib/x86_64-linux-gnu"])
    subprocess.run(cmd,check=True)
    subprocess.run([cmake,"--build",str(build_dir),"--target","indexbuilder","-j5"],check=True)


def build():
    INDEX.mkdir(parents=True, exist_ok=True)
    x = np.load(BASE, mmap_mode="r")
    path = ROOT / "base.sptag"
    if not path.is_file():
        with path.open("wb") as f, BASE.open("rb") as src:
            f.write(struct.pack("<ii", *x.shape))
            src.seek(x.offset)
            shutil.copyfileobj(src, f, length=1 << 20)
    assert path.stat().st_size == 8 + x.nbytes
    conf = ROOT / "build.ini"
    conf.write_text(f"""[Base]
ValueType=Float
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=512
VectorPath={path}
VectorType=DEFAULT
IndexDirectory={INDEX}

[SelectHead]
isExecute=true
TreeNumber=1
BKTKmeansK=16
BKTLeafSize=8
SamplesNumber=500
SelectThreshold=10
SplitFactor=6
SplitThreshold=25
Ratio=0.02
NumberOfThreads=8

[BuildHead]
isExecute=true
NeighborhoodSize=32
TPTNumber=8
TPTLeafSize=1000
MaxCheck=512
MaxCheckForRefineGraph=256
RefineIterations=2
NumberOfThreads=8

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
InternalResultNum=32
ReplicaCount=3
PostingPageLimit=256
NumberOfThreads=8
MaxCheck=128
TmpDir={ROOT}
SearchInternalResultNum=64
ResultNum=10
MaxDistRatio=8.0
""")
    subprocess.run([str(SPTAG / "Release/indexbuilder"), "-c",str(conf), "-d","512","-v","Float",
                    "-f","DEFAULT","-i","FromFile","-o",str(INDEX),"-a","SPANN"], check=True)


def convert():
    original = INDEX / "SPTAGFullList.bin"
    payload = np.memmap(original, "u1", "r")
    nheads, n, dim, data_page = struct.unpack_from("<4i", payload)
    assert (n, dim) == (1000000, DIM)
    header = np.frombuffer(payload, dtype=[("page","<i4"),("offset","<u2"),("count","<i4"),("npages","<u2")],
                           count=nheads,offset=16)
    counts = header["count"].astype("i4")
    pages = (counts.astype("i8")*RECORD.itemsize+PAGE-1)//PAGE
    offsets = np.r_[0,np.cumsum(pages)].astype("i4")
    fp32 = np.dtype([("id","<i4"), ("x","<f4",DIM)])
    image = np.memmap(ROOT/"posting.f16.img","u1","w+",shape=int(offsets[-1])*PAGE)
    freq = np.zeros(n, "i4")
    for i in range(nheads):
        count = int(counts[i])
        src_offset = (int(header[i]["page"])+data_page)*PAGE+int(header[i]["offset"])
        src = np.frombuffer(payload,fp32,count,src_offset)
        dst = np.frombuffer(image,RECORD,count,int(offsets[i])*PAGE)
        dst["id"] = src["id"]
        dst["x"] = src["x"]
        np.add.at(freq,src["id"],1)
    image.flush()
    heads=np.fromfile(INDEX/"SPTAGHeadVectorIDs.bin","<u8").astype("i4")
    assert len(heads)==nheads and np.all(freq[heads]==0)
    freq[heads]+=1
    assert freq.max() <= 3
    np.savez(ROOT/"directory.npz",counts=counts,offsets=offsets,heads=heads,
             occurrences=np.bincount(freq))
    print(nheads, counts.sum(), counts.max(), offsets[-1], np.bincount(freq))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["builder","build","convert"])
    args=p.parse_args()
    {"builder":builder,"build":build,"convert":convert}[args.step]()
