"""Build the BANG input files for the shared 1M database and benchmark queries."""
import argparse
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("build/tier-frontier/graph")
DATA = Path("build/laion-ivf/data")
QUERIES = Path("build/laion-ivf/graph-v1/query.npy")
PREFIX = OUT / "laion"


def write_pq(base):
    import faiss
    from scipy.spatial import cKDTree

    n, d = base.shape
    chunks = 256
    width = d // chunks
    sample = np.random.default_rng(631).choice(n, 16384, replace=False)
    train = np.asarray(base[sample], dtype=np.float32)
    pq = faiss.ProductQuantizer(d, chunks, 8)
    pq.cp.niter = 12
    faiss.omp_set_num_threads(4)
    pq.train(train)
    centers = faiss.vector_to_array(pq.centroids).reshape(chunks, 256, width)
    print("trained PQ", flush=True)
    sections = [centers.transpose(1, 0, 2).copy().reshape(256, d),
                np.zeros((d, 1), "f4"), np.arange(0, d + 1, width, dtype="u4")[:, None]]
    offsets = np.cumsum([40] + [8 + arr.nbytes for arr in sections])
    with open(str(PREFIX) + "_pq_pivots.bin", "wb") as f:
        f.write(struct.pack("<II4Q", 4, 1, *offsets))
        for arr in sections:
            f.write(struct.pack("<II", *arr.shape))
            arr.tofile(f)
    # Encode with exact nearest-centroid lookup in 2D. Each 8-bit code
    # uses the same pivots as the upstream query-side ADC distance table.
    trees = [cKDTree(c) for c in centers]
    codes_path = str(PREFIX) + "_pq_compressed.bin"
    with open(codes_path + ".partial", "wb") as f, ThreadPoolExecutor(4) as pool:
        f.write(struct.pack("<II", n, chunks))
        for start in range(0, n, 16384):
            rows = np.ascontiguousarray(base[start:start + 16384].reshape(-1, chunks, width).transpose(1,0,2))
            def encode(i):
                return trees[i].query(rows[i], workers=1)[1].astype("u1")
            np.stack(list(pool.map(encode, range(chunks))), axis=1).tofile(f)
            if start % 131072 == 0:
                print("encoded", start + len(rows[0]), flush=True)
    os.replace(codes_path + ".partial", codes_path)


def graph_file(base, vamana):
    n, d = base.shape
    degree = 64
    stride = 4 * (d + 1 + degree)
    binary = open(vamana, "rb")
    _, bound, entry, frozen = struct.unpack("<QIIQ", binary.read(24))
    assert bound == degree and frozen == 0

    with open(str(PREFIX) + "_disk.bin", "wb") as f:
        for start in range(0, n, 8192):
            raw = base[start:start + 8192]
            rows = np.zeros((len(raw), d + 1 + degree), dtype="<u4")
            rows[:, :d] = raw.view("u4")
            for row in rows:
                count, = struct.unpack("<I", binary.read(4))
                assert 0 < count <= degree
                ids = np.unique(np.frombuffer(binary.read(4 * count), dtype="<u4"))
                row[d] = len(ids)
                row[d + 1:d + 1 + len(ids)] = ids
            rows.tofile(f)
    host_records = np.memmap(str(PREFIX) + "_disk.bin", mode="r", dtype="u4", shape=(n,d+1+degree))
    image = np.memmap(OUT / "graph.f16.pages", mode="w+", dtype="u1", shape=((n+2)//3, 4096))
    for p in range(0, len(image), 8192):
        page = image[p:p+8192]
        raw = host_records[3*p:3*(p+len(page))]
        packed = np.zeros((len(page)*3, 1284), dtype="u1")
        packed[:len(raw),:1024] = raw[:,:d].view("f4").astype("f2").view("u1").reshape(-1,1024)
        packed[:len(raw),1024:] = np.ascontiguousarray(raw[:,d:]).view("u1")
        page[:, :3852] = packed.reshape(-1,3852)
    image.flush()
    assert not binary.read(1)
    binary.close()
    Path(str(PREFIX) + "_disk_metadata.bin").write_bytes(struct.pack("<QQIIII", entry, stride, 2, d, degree, n))
    q = np.load(QUERIES, mmap_mode="r")[:1024]
    with (OUT / "query.bin").open("wb") as f:
        f.write(struct.pack("<II", *q.shape))
        q.tofile(f)
    print("nodes", n, "entry", entry, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["pq", "graph"])
    p.add_argument("--vamana", type=Path)
    args = p.parse_args()
    base = np.load(DATA / "base.npy", mmap_mode="r")
    if args.step == "pq":
        write_pq(base)
    else:
        graph_file(base, args.vamana or OUT / "vamana.bin")
