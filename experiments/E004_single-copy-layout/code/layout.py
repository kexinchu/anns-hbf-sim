"""Repack vector IDs, preserving the complete selected candidate sets in every batch."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0,"experiments/E001_media-crossover/code")
from replay import engine, record, FILE_SHA, SPANN, ranges

EXP=Path("experiments/E004_single-copy-layout")
cfg=json.loads((EXP/"configs/layout.json").read_text())
n=cfg["rows"]
out=Path(sys.argv[1])
d=np.load(record(SPANN/"directory.npz"))
offsets,record_offsets=d["offsets"],d["record_offsets"]
ids=np.fromfile(record(SPANN/"posting_ids.i32"),"<i4")
truth=np.load(record(Path("build/laion-ivf/scale/data/30m.gt.npy")))[256:1280]
trace=np.load(record(SPANN/"staged/p35.npz"))
rows=trace["data"]
heads=trace["selected_heads"].reshape(len(rows),4,-1)
active=trace["active"].reshape(heads.shape)
answers=trace["answers"].reshape(len(rows),4,10)
assert (ids>=0).all() and ids.max()<n and len(ids)==record_offsets[-1]
assert len(offsets)<2**17 and len(d["occurrences"])==4
assert len(rows)==512
# Padding uses a sentinel greater than any head. Reverse insertion yields an
# ascending triple. Each list was validated to contain each ID at most once.
signature=np.full(n,2**51-1,dtype="u8")
for h in reversed(range(len(offsets)-1)):
    members=ids[record_offsets[h]:record_offsets[h+1]]
    assert (np.diff(members)>0).all()
    assert ((signature[members] & 131071)==131071).all()
    signature[members]=(signature[members]>>17) | (h<<34)
vr_extra=ids.nbytes+n*4+offsets.nbytes+record_offsets.nbytes
print("index bytes",vr_extra,flush=True)
real=np.arange(n,dtype="i4")
def permutation(key):
    order=np.argsort(key,kind="stable").astype("i4")
    slot=np.empty_like(order)
    slot[order]=real
    np.testing.assert_array_equal(order[slot],real)
    return slot,order

maps={"id":(real,real),"owner":permutation(signature>>34),"tuple":permutation(signature)}
for name,(slot,order) in maps.items():
    FILE_SHA[name+"-slot"]=hashlib.sha256(slot.tobytes()).hexdigest()
    print(name,FILE_SHA[name+"-slot"],flush=True)
del signature
with tempfile.TemporaryDirectory() as temp:
    time=engine(Path(temp))
    layout_names=["replica",*maps]
    pages=np.zeros((len(rows),len(layout_names)),dtype="i4")
    ms=np.zeros((*pages.shape,len(cfg["depths"])))
    for i,r in enumerate(rows):
        assert (r[0],r[1])==(i//256,(i%256)*4)
        gt=truth[int(r[1]):int(r[1])+4]
        assert (answers[i,:,:,None]==gt[:,None,:]).any(1).sum()==r[2]
        selected=np.unique(heads[i][active[i]])
        logical=np.concatenate([ids[record_offsets[h]:record_offsets[h+1]] for h in selected])
        demand=[ranges(offsets[selected],offsets[selected+1])]
        for name,(slot,order) in maps.items():
            position=slot[logical]
            assert (order[position]==logical).all()
            unique=np.unique(position//4)
            demand.append(ranges(unique,unique+1))
        for j,(start,end) in enumerate(demand):
            pages[i,j]=(end-start).sum()
            for k,depth in enumerate(cfg["depths"]):
                ticks=time(start.ctypes.data,end.ctypes.data,len(start),depth,cfg["link_gbs"])
                ms[i,j,k]=ticks/(3e6*cfg["link_gbs"])
        if i%64==0: print("batch",i,flush=True)
np.testing.assert_array_equal(pages[:,0],rows[:,6])
np.testing.assert_allclose(ms[:,0,-1],rows[:,5],rtol=0,atol=1e-10)
np.savez_compressed(out/"layout.npz",names=layout_names,depths=cfg["depths"],pages=pages,
                    wait_ms=ms,gpu_ms=rows[:,3:5].sum(1),hits=rows[:,2],extra_bytes=vr_extra,
                    payload_bytes=[int(offsets[-1])*4096]+[n*1024]*3)
(out/"input-sha256.json").write_text(json.dumps(FILE_SHA,indent=2)+"\n")
print("Verified bijections, all batch members, default page counts and all reference waits.")
