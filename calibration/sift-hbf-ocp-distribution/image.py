"""Construct and independently verify complete SIFT host blocks with explicit out-of-corpus bytes."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BUILD=ROOT/"build/hbf-ftl-audit"
INPUT=BUILD/"sift-1m-check"
WORK=BUILD/"sift-ocp-distribution"
IMAGE=WORK/"canonical-blocks.payload"
SIFT=Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
BYTES=4096
STRIDE=256
BLOCK=256

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def padding(p):
    return hashlib.shake_256(f"sift-ocp-image-padding-{p}".encode()).digest(BYTES)

def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    listed=np.loadtxt(INPUT/"full.pages",dtype=np.int64)
    assert np.array_equal(listed,np.arange(125000))
    data=np.memmap(INPUT/"full.payload",dtype=np.uint8,mode="r").reshape(125000,BYTES)
    assert sha(INPUT/"full.payload")==json.loads((INPUT/"metadata.json").read_text())["base_payload_sha256"]
    zeros=np.unique(listed-listed//STRIDE%BLOCK*STRIDE)
    assert len(zeros)==512
    with IMAGE.with_suffix(".part").open("wb") as stream:
        for first in zeros.tolist():
            pages=first+np.arange(BLOCK)*STRIDE
            stream.write(data[pages[pages<len(data)]].tobytes())
            for p in pages[pages>=len(data)].tolist():
                stream.write(padding(p))
    IMAGE.with_suffix(".part").replace(IMAGE)
    mirror=np.memmap(IMAGE,dtype=np.uint8,mode="r").reshape(len(zeros),BLOCK,BYTES)
    base=np.memmap(SIFT/"sift_base.fvecs",dtype="<i4",mode="r").reshape(-1,129)
    assert len(base)==1000000 and np.all(base[:,0]==128)
    # Walk global pages in increasing order, independent of the construction's block loop.
    for p in range(0,mirror.size//BYTES,512):
        pages=np.arange(p,p+512)
        group=pages//(BLOCK*STRIDE)*STRIDE+pages%STRIDE
        pos=pages//STRIDE%BLOCK
        actual=mirror[group,pos]
        end=min(p+512,len(data))
        if p<end:
            assert actual[:end-p].tobytes()==base[p*8:end*8,1:].tobytes()
        for g in pages[pages>=len(data)].tolist():
            assert actual[g-p].tobytes()==padding(g)
    info=dict(blocks=len(zeros),pages_per_block=BLOCK,global_page_stride=STRIDE,corpus_pages=len(data),
              filled_tail_pages=mirror.size//BYTES-len(data),host_mirror_bytes=IMAGE.stat().st_size,
              canonical_sha256=sha(IMAGE),physical_input_sha256=sha(INPUT/"full.payload"),
              source_fvecs_sha256=sha(SIFT/"sift_base.fvecs"))
    (HERE/"image.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)
if __name__=="__main__":
    prepare()
