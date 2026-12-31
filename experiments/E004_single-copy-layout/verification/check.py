"""T010: verify layout maps, all physical page counts and sampled transaction timing."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

EXP = Path("experiments/E004_single-copy-layout")
RAW = EXP / "results/layout-001/raw"
VERIFY = EXP / "verification"
BASE = Path("build/tier30/spann")
N = 30_000_000


def digest(p):
    hash_state = hashlib.sha256()
    with p.open("rb") as src:
        for block in iter(lambda: src.read(1024*1024), b""):
            hash_state.update(block)
    return hash_state.hexdigest()


def provenance():
    meta = json.loads((RAW.parent / "run.json").read_text())
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    for key, value in meta["source_versions"].items():
        if key == "git_head":
            assert subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip() == value
        else:
            assert digest(Path(key)) == value
    inventory = json.loads((RAW / "input-sha256.json").read_text())
    for key, value in inventory.items():
        if not key.endswith("-slot") and not key.startswith("generated:"):
            assert digest(Path(key)) == value
    return inventory


def audit(lib):
    inventory = provenance()
    saved = dict(np.load(RAW / "layout.npz"))
    src = dict(np.load(BASE / "staged/p35.npz"))
    ind = dict(np.load(BASE / "directory.npz"))
    ids = np.memmap(BASE / "posting_ids.i32", dtype="<i4", mode="r")
    first = np.ascontiguousarray(ind["record_offsets"], dtype="<i8")
    page_starts = ind["offsets"]
    assert len(ids) == first[-1]
    assert np.array_equal(np.diff(first), ind["counts"])
    assert np.array_equal(np.diff(page_starts), (1028*np.diff(first)+4095)//4096)
    slots = {name:np.empty(N, "i4") for name in ("owner","tuple")}
    lib.assign_slots.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.assign_slots.restype = None
    lib.assign_slots(N, ids.ctypes.data, first.ctypes.data, len(first)-1,
                     slots["owner"].ctypes.data, slots["tuple"].ctypes.data)
    slots["id"] = np.arange(N, dtype="i4")
    maps = {}
    for scheme, mapping in slots.items():
        fingerprint = hashlib.sha256(mapping).hexdigest()
        assert fingerprint == inventory[scheme+"-slot"]
        maps[scheme] = fingerprint
    times = saved["wait_ms"]
    limits = saved["depths"]
    names = list(saved["names"])
    assert names == ["replica", "id", "owner", "tuple"]
    assert list(limits) == [512,4096,20000]
    assert np.array_equal(saved["payload_bytes"],[int(page_starts[-1])*4096]+[N*1024]*3)
    extra = 4*len(ids) + 4*N + 12*len(first)
    assert int(saved["extra_bytes"]) == extra
    truth = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    hit = (src["answers"][:,:,None]==np.tile(truth,(2,1))[:,None,:]).any(1).reshape(512,40)
    np.testing.assert_array_equal(hit.sum(1),saved["hits"])
    np.testing.assert_array_equal(src["data"][:,3:5].sum(1),saved["gpu_ms"])
    np.testing.assert_allclose(times[:,0,-1],src["data"][:,5],rtol=0,atol=1e-10)
    lib.barrier.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    lib.barrier.restype = ct.c_int64
    batches = np.unique(np.r_[np.arange(0,512,31),511,np.argmax(saved["pages"],axis=0),
                              np.argmin(saved["pages"],axis=0)])
    samples = 0
    for i,(a,b) in enumerate(zip(src["offsets"],src["offsets"][1:])):
        heads = src["page_lists"][a:b].astype("i8")
        members = np.unique(np.concatenate([ids[first[h]:first[h+1]] for h in heads]))
        replica_pages = np.concatenate([np.arange(page_starts[h],page_starts[h+1],dtype="i4")
                                        for h in heads])
        for j, name in enumerate(names):
            pages = replica_pages if j == 0 else np.unique(slots[name][members] >> 2)
            assert len(pages) == int(saved["pages"][i,j])
            if i in batches:
                pages = np.ascontiguousarray(pages, dtype="i4")
                assert (np.diff(pages)>0).all()
                for k, qd in enumerate(limits):
                    elapsed = lib.barrier(pages.ctypes.data, len(pages), int(qd))
                    assert elapsed == round(times[i,j,k]*3e6)
                    samples += 1
    output = {}
    for j, layout in enumerate(names):
        output[str(layout)] = {}
        for k, qd in enumerate(limits):
            duration = saved["gpu_ms"] + times[:,j,k]
            base = (saved["gpu_ms"] + times[:,0,k]).mean()
            output[str(layout)][str(qd)] = dict(
                pages_q=saved["pages"][:,j].sum()/2048,
                ms=duration.mean(), hbf_ms=times[:,j,k].mean(),
                qps=2048e3/duration.sum(), p99=np.percentile(duration,99),
                fraction=base/duration.mean(),
                budget90_us=(base/.9-duration.mean())*1e3)
    print(json.dumps(dict(mappings=maps, physical_page_checks=512*len(names),
                        sample_batches=batches.tolist(), heap_checks=samples,
                        recall=hit.mean(), extra_bytes=extra, results=output),indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=VERIFY) as work:
        so = Path(work) / "review.so"
        subprocess.run(["g++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-shared","-fPIC",
                        str(VERIFY/"independent.cpp"),"-o",str(so)], check=True)
        audit(ct.CDLL(str(so)))
