"""Prepare read-only resident routing metadata and a byte-exact full SIFT1M media image."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/laion-ivf-rabitq'))
from sift_batch_joint_cpu import coarse_geometry, vectors, digest, THREADS
import faiss

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('scratch',type=Path)
    args=parser.parse_args(); src=args.data;out=args.scratch
    out.mkdir(parents=True,exist_ok=True)
    base=np.load(src/'sift_base.npy',mmap_mode='r')
    assert base.shape==(1_000_000,128) and base.dtype==np.float32
    native=np.memmap(src/'sift_base.fvecs',dtype='<i4',mode='r').reshape(-1,129)
    with (out/'full.payload').open('wb') as s:
        for i in range(0,len(base),8192):
            v=base[i:i+8192]
            assert np.all(native[i:i+8192,0]==128) and np.array_equal(v,native[i:i+8192,1:].view('<f4'))
            s.write(v.tobytes())
    (out/'full.pages').write_text(''.join(f'{p}\n' for p in range(len(base)//8)))
    print('full image ready',flush=True)
    # This exact geometry was already checked on the separate SIFT shared-list experiment.
    faiss.omp_set_num_threads(THREADS)
    centers,labels,sizes=coarse_geometry(base,vectors(src/'sift_learn.fvecs','<f4'))
    known=json.loads((ROOT/'build/anns-cross-feedback/sift-batch-joint.json').read_text())
    assert hashlib.sha256(centers.tobytes()).hexdigest()==known['centroids_sha256']
    assert hashlib.sha256(labels.tobytes()).hexdigest()==known['labels_sha256']
    order=np.argsort(labels,kind='stable').astype(np.int32)
    np.save(out/'centers.npy',centers);np.save(out/'by-cell.npy',order)
    np.save(out/'starts.npy',np.r_[0,np.cumsum(sizes)])
    dst=np.lib.format.open_memmap(out/'routing32.npy','w+',dtype='u1',shape=(len(base),32))
    for i in range(0,len(base),8192):
        block=base[i:i+8192,::4]
        dst[i:i+8192]=block
        assert np.array_equal(block,dst[i:i+8192])
    del dst
    data=np.memmap(src/'index/sift',dtype='u1',mode='r')
    size,degree,seed,frozen=struct.unpack_from('<QIIQ',data)
    assert len(data)==size and degree==32 and frozen==0
    front=np.lib.format.open_memmap(out/'graph-offsets.npy','w+',dtype='<i8',shape=(len(base)+1,))
    encoded=np.frombuffer(data,dtype='<u4',offset=24)
    off=0
    for i in range(len(base)):
        front[i]=off
        n=int(encoded[off])
        assert 0<n<=degree
        off+=1+n
    front[-1]=off
    assert off==len(encoded) and int(encoded.max())<len(base)
    del front
    files={n:digest(src/n) for n in ('sift_base.fvecs','sift_learn.fvecs','sift_query.fvecs','sift_groundtruth.ivecs','index/sift')}
    assert all(files[f'sift_{n}.{ext}']==known['hashes'][n] for n,ext in (
        ('learn','fvecs'),('base','fvecs'),('query','fvecs'),('groundtruth','ivecs')))
    m=dict(graph_start=seed,graph_degree_limit=degree,graph_edges=len(encoded)-len(base),
           full_media_pages=len(base)//8,vectors=len(base),dim=128,data_sha256=files,
           base_payload_sha256=digest(out/'full.payload'),centers_sha256=known['centroids_sha256'],
           labels_sha256=known['labels_sha256'],faiss=faiss.__version__)
    (out/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    print(json.dumps(m),flush=True)
if __name__=='__main__':main()
