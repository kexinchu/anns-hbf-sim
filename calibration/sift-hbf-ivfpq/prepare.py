"""Train a native residual Faiss IVFPQ and export its actual inverted-list bytes."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRATCH = ROOT / "build/hbf-ftl-audit/sift-ivfpq"
SIFT = ROOT / "build/hbf-ftl-audit/sift-1m-check"
DATA = Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
PAGE = 4096
M = 16
NC = 1024
FIRST = {"aligned": 131072, "append": 125000, "lane-matched": 131080}
SEED = 20261212


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def vecs(path,dim,dtype):
    a = np.memmap(path,dtype="<i4",mode="r").reshape(-1,dim+1)
    assert np.all(a[:,0]==dim)
    return a[:,1:].view(dtype)


def lists(index,i):
    inv=index.invlists
    n=inv.list_size(i)
    p=inv.get_codes(i)
    rid=inv.get_ids(i)
    try:
        codes=faiss.rev_swig_ptr(p,n*index.code_size).reshape(n,index.code_size).copy()
        ids=faiss.rev_swig_ptr(rid,n).copy()
    finally:
        inv.release_codes(i,p)
        inv.release_ids(i,rid)
    return ids,codes


def prepare(args):
    scratch=args.scratch
    scratch.mkdir(parents=True,exist_ok=True)
    old=json.loads((args.sift/"metadata.json").read_text())
    assert digest(args.sift/"full.payload")==old["base_payload_sha256"]
    faiss.omp_set_num_threads(4)
    centers=np.load(args.sift/"centers.npy")
    assert hashlib.sha256(centers.tobytes()).hexdigest()==old["centers_sha256"]
    bycell=np.load(args.sift/"by-cell.npy")
    starts=np.load(args.sift/"starts.npy")
    labels=np.zeros(len(bycell),dtype=np.int32)
    labels[bycell]=np.repeat(np.arange(NC),np.diff(starts))
    assert hashlib.sha256(labels.tobytes()).hexdigest()==old["labels_sha256"]
    learn=vecs(args.data/"sift_learn.fvecs",128,"<f4")
    base=np.load(args.data/"sift_base.npy",mmap_mode="r")
    train=np.random.default_rng(SEED).choice(len(learn),32768,replace=False)
    quantizer=faiss.IndexFlatL2(128)
    quantizer.add(centers)
    index=faiss.IndexIVFPQ(quantizer,128,NC,M,8,faiss.METRIC_L2)
    index.pq.cp.niter=15
    index.pq.cp.seed=SEED
    index.use_precomputed_table=-1
    assert index.by_residual
    index.train(np.ascontiguousarray(learn[train]))
    assert np.array_equal(quantizer.reconstruct_n(0,NC),centers) and index.is_trained
    print("Trained Faiss PQ codebooks",flush=True)
    for lower in range(0,len(base),16384):
        vectors=np.ascontiguousarray(base[lower:lower+16384])
        assigned=labels[lower:lower+len(vectors)].astype(np.int64)
        ids=np.arange(lower,lower+len(vectors),dtype=np.int64)
        index.add_core(len(ids),faiss.swig_ptr(vectors),faiss.swig_ptr(ids),faiss.swig_ptr(assigned))
    assert index.ntotal==len(base) and index.code_size==M and index.pq.dsub==8
    index.nprobe=8
    native_path=scratch/"sift-IVF1024-PQ16x8.faiss"
    faiss.write_index(index,str(native_path))
    codebooks=faiss.vector_to_array(index.pq.centroids).reshape(M,256,8)
    np.save(scratch/"pq.npy",codebooks)
    np.save(scratch/"coarse.npy",centers)
    counts=np.diff(starts)
    pages=(counts*(M+8)+PAGE-1)//PAGE
    offsets=np.r_[0,np.cumsum(pages)]
    np.save(scratch/"sizes.npy",counts)
    np.save(scratch/"page offsets.npy",offsets)
    payload=scratch/"full.payload"
    with payload.open("wb") as dest:
        with (args.sift/"full.payload").open("rb") as src:
            copyfileobj(src,dest,8*1024**2)
        for c in range(NC):
            ids,codes=lists(index,c)
            assert len(ids)==counts[c] and np.array_equal(np.sort(ids),bycell[starts[c]:starts[c+1]])
            content=codes.tobytes()+ids.astype("<i8").tobytes()
            dest.write(content);dest.write(bytes(-len(content)%PAGE))
    maps={}
    for kind,begin in FIRST.items():
        page_map=scratch/(kind+".pages")
        with page_map.open("w") as p:
            p.writelines(f"{i}\n" for i in range(125000))
            p.writelines(f"{begin+i}\n" for i in range(offsets[-1]))
        maps[kind]=digest(page_map)
    report=dict(faiss=faiss.__version__,kind="IndexIVFPQ, squared L2, residual ADC",nlist=NC,M=M,nbits=8,
                entries=len(base),vector_pages=125000,list_pages=int(offsets[-1]),useful_list_bytes=len(base)*(M+8),
                padded_list_bytes=int(offsets[-1])*PAGE,coarse_bytes=centers.nbytes,pq_codebook_bytes=codebooks.nbytes,
                training=dict(residual_training_count=len(train),seed=SEED,pq_iterations=15,coarse_centers=old["centers_sha256"],assigned_cells=old["labels_sha256"]),
                native_index_sha256=digest(native_path),medium_payload_sha256=digest(payload),map_sha256=maps,
                files={p:digest(scratch/p) for p in ("pq.npy","coarse.npy","sizes.npy","page offsets.npy")})
    (scratch/"image.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sift",type=Path,default=SIFT)
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--scratch",type=Path,default=SCRATCH)
    prepare(ap.parse_args())
