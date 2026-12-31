"""T018. Build independent per-batch SHA-256, waits and a CPU distance spot check."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

BASE = Path("build/tier30/spann")
AUDIT = Path("experiments/E008_gpu-single-copy/verification")
LAYOUT = Path("experiments/E004_single-copy-layout")
N = 30_000_000
RECORD = np.dtype([("id","<i4"), ("vector","<f2",512)])


def slots(lib, ids, records):
    result = np.empty(N,"i4")
    owner = np.empty_like(result)
    lib.assign_slots.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    lib.assign_slots.restype = None
    lib.assign_slots(N, ids.ctypes.data, records.ctypes.data, len(records)-1,
                     owner.ctypes.data, result.ctypes.data)
    prior = json.loads((LAYOUT/"results/layout-001/raw/input-sha256.json").read_text())
    assert hashlib.sha256(result).hexdigest() == prior["tuple-slot"]
    return result


def cpu_audit(batch, q, rank, valid, directory, image, head_vectors, saved):
    all_queries = []
    for lane in range(4):
        row = batch*4 + lane
        vec = q[row%1024].astype("f8")
        winners = {}
        def consider(ids, x):
            distances = np.square(x.astype("f8") - vec).sum(1)
            chosen = np.lexsort((ids,distances))[:10]
            for k in chosen:
                winners[int(ids[k])] = float(distances[k])
        h = rank[row,:10]
        consider(directory["heads"][h],head_vectors[h].astype("<f2"))
        for head in rank[row,valid[row]]:
            addr = int(directory["offsets"][head]) * 4096
            size = int(directory["counts"][head])
            arr = np.frombuffer(image,RECORD,size,offset=addr)
            consider(arr['id'],arr['vector'])
        exact = sorted(winners, key=lambda row_id:(winners[row_id],row_id))[:10]
        candidate = saved[row].tolist()
        assert candidate == exact
        all_queries.append(dict(query=row%1024, fp64_ids=exact, exact_order=(candidate==exact)))
    return all_queries


def build(lib):
    ind = dict(np.load(BASE/"directory.npz"))
    prior = dict(np.load(LAYOUT/"results/layout-001/raw/layout.npz"))
    trace = dict(np.load(BASE/"staged/p35.npz"))
    ids = np.memmap(BASE/"posting_ids.i32", "<i4", "r")
    records = np.ascontiguousarray(ind["record_offsets"],dtype="<i8")
    lookup = slots(lib, ids, records)
    lib.barrier.argtypes = [ct.c_void_p,ct.c_int,ct.c_int]
    lib.barrier.restype = ct.c_int64
    rank, valid = trace["selected_heads"], trace["active"]
    query = np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
    image = np.memmap(BASE/"posting.f16.img","u1","r")
    vectors = np.memmap(BASE/"index/SPTAGHeadVectors.bin","<f4","r",offset=8,shape=(len(records)-1,512))
    sample = set([0,128,255,256,379,511,int(prior["pages"][:,3].argmax()),int(prior["pages"][:,3].argmin())])
    depths = [512,4096,20000]
    np.testing.assert_array_equal(depths,prior["depths"])
    digests, waits, counts, reference = [], [], [], {}
    for i in range(512):
        span = slice(i*4,i*4+4)
        selected = np.unique(rank[span][valid[span]]).astype("i8")
        start,end = trace["offsets"][i:i+2]
        np.testing.assert_array_equal(selected,trace["page_lists"][start:end])
        rows = np.concatenate([ids[records[h]:records[h+1]] for h in selected])
        pages = np.unique(lookup[rows]//4).astype("<i4")
        replica = np.concatenate([np.arange(ind["offsets"][h],ind["offsets"][h+1],dtype="<i4")
                                  for h in selected])
        digests.append(hashlib.sha256(pages).hexdigest())
        counts.append([len(replica),len(pages)])
        checks = [[lib.barrier(v.ctypes.data, len(v), qd)/3e6 for qd in depths] for v in (replica,pages)]
        waits.append(checks)
        if i in sample:
            reference[i] = cpu_audit(i,query,rank,valid,ind,image,vectors,trace["answers"])
    np.testing.assert_array_equal(counts,prior["pages"][:,[0,3]])
    np.testing.assert_allclose(waits,prior["wait_ms"][:,[0,3],:],atol=1e-10,rtol=0)
    print(json.dumps(dict(page_sha256=digests,pages=counts,depths=depths,wait_ms=waits,fp64=reference)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=AUDIT) as tmp:
        lib = Path(tmp) / "ref.so"
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-Werror","-Wall",
                        str(LAYOUT/"verification/independent.cpp"),"-o",str(lib)],check=True)
        build(ct.CDLL(str(lib)))
