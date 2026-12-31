"""Export all original metadata and vector pages plus per-address padding in 2×2×16 block order."""
import hashlib
import json
from pathlib import Path
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build/hbf-ftl-audit"
WORK = BUILD / "sift-ocp-metadata"
DATA = Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
SERVER = BUILD / "ocp-replay-driver/rolling_page_server"
PIN = "215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80"
PAGE = 4096
CELLS = 256
STRIDE = 64

def paths(mode):
    if mode=="ivfpq":
        cache = BUILD / "sift-ivfpq"
        return cache, cache/"aligned.pages", cache/"full.payload"
    cache = BUILD/"sift-adjacency"
    return cache, cache/"combined.pages", cache/"combined.payload"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def padding(p):
    return hashlib.shake_256(f"sift-ocp-metadata-padding-{p}".encode()).digest(PAGE)

def build(mode):
    WORK.mkdir(parents=True,exist_ok=True)
    cache, page_map, payload = paths(mode)
    manifest = json.loads((cache/"image.json").read_text())
    assert digest(payload)==manifest["medium_payload_sha256" if mode=="ivfpq" else "combined_payload_sha256"]
    pages=np.loadtxt(page_map,dtype=np.int64)
    assert np.all(np.diff(pages)>0)
    original=np.memmap(payload,dtype=np.uint8,mode="r").reshape(-1,PAGE)
    assert len(original)==len(pages)
    bases=np.unique(pages-(pages//STRIDE%CELLS)*STRIDE)
    mirror=WORK/f"{mode}.image"
    with mirror.with_suffix(".part").open("wb") as output:
        for base in bases:
            group=base+np.arange(CELLS)*STRIDE
            ix=np.searchsorted(pages,group)
            used=(ix<len(pages)) & (pages[np.minimum(ix,len(pages)-1)]==group)
            buf=np.empty((CELLS,PAGE),dtype=np.uint8)
            buf[used]=original[ix[used]]
            for pos in np.flatnonzero(~used):
                buf[pos]=np.frombuffer(padding(group[pos]),dtype=np.uint8)
            output.write(buf.tobytes())
    mirror.with_suffix(".part").replace(mirror)
    raw=np.memmap(mirror,dtype=np.uint8,mode="r").reshape(-1,CELLS,PAGE)
    # Confirm every published sparse page byte from exported global DLU, independently of write order.
    for j in range(0,len(pages),512):
        g=pages[j:j+512]
        off=g//STRIDE%CELLS
        idx=np.searchsorted(bases,(g//(STRIDE*CELLS))*(STRIDE*CELLS)+g%STRIDE)
        assert np.array_equal(raw[idx,off],original[j:j+len(g)])
    record=dict(listed_pages=len(pages),blocks=len(bases),mirror_bytes=mirror.stat().st_size,
                filled_pages=len(bases)*CELLS-len(pages),sha256=digest(mirror),
                payload_sha256=digest(payload),map_sha256=digest(page_map),global_stride=STRIDE)
    (HERE/f"{mode}-image.json").write_text(json.dumps(record,indent=2)+"\n")
    print(mode,record,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("ivfpq","graph"))
    build(p.parse_args().mode)
