"""Build a shared full SIFT1M vector and graph image, aligned at a fresh stripe of blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VECTOR_PAGES=125000
GRAPH_BASE=131072
ROWS_PER_PAGE=32
PADDING=np.uint32(2**32-1)


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def prepare(data,sift,scratch):
    scratch.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((sift/'metadata.json').read_text())
    path=data/'index/sift'
    assert digest(path)==metadata['data_sha256']['index/sift']
    assert digest(sift/'full.payload')==metadata['base_payload_sha256']
    with path.open('rb') as graph:
        total,degree,entry,frozen=struct.unpack('<QIIQ',graph.read(24))
    assert total==path.stat().st_size and degree==32 and entry==metadata['graph_start'] and not frozen
    words=np.memmap(path,dtype='<u4',offset=24,mode='r')
    offsets=np.load(sift/'graph-offsets.npy',mmap_mode='r')
    n=len(offsets)-1
    assert n%ROWS_PER_PAGE==0 and n==1000000 and GRAPH_BASE%(256*64)==0 and GRAPH_BASE>=VECTOR_PAGES
    pages=n//ROWS_PER_PAGE
    with (scratch/'combined.pages').open('w') as index:
        index.writelines(f'{p}\n' for p in range(VECTOR_PAGES))
        index.writelines(f'{GRAPH_BASE+p}\n' for p in range(pages))
    with (scratch/'combined.payload').open('wb') as dst:
        with (sift/'full.payload').open('rb') as src:shutil.copyfileobj(src,dst)
        for begin in range(0,n,4096):
            ix=offsets[begin:min(n,begin+4096)]
            lens=words[ix]
            np.testing.assert_array_equal(lens,offsets[begin+1:begin+1+len(ix)]-ix-1)
            assert lens.min()>0 and lens.max()<=32
            cells=ix[:,None]+1+np.arange(32)[None,:]
            valid=np.arange(32)[None,:]<lens[:,None]
            rows=np.full((len(ix),32),PADDING,dtype='<u4')
            rows[valid]=words[cells[valid]]
            dst.write(rows.tobytes())
    result=dict(graph_first_logical_page=GRAPH_BASE,vector_pages=VECTOR_PAGES,graph_pages=pages,
                rows_per_graph_page=ROWS_PER_PAGE,neighbor_slots_per_row=32,
                graph_src_sha256=digest(path),combined_payload_sha256=digest(scratch/'combined.payload'),
                vector_src_sha256=metadata['base_payload_sha256'],graph_bytes=n*128,nodes=n,
                edges=metadata['graph_edges'],entry=entry)
    (scratch/'image.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    p.add_argument('--sift',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    p.add_argument('--scratch',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-adjacency')
    q=p.parse_args();prepare(q.data,q.sift,q.scratch)
