"""T026. Independent position assignment, grouping and sampled heap service."""
import ctypes as ct, hashlib, json, subprocess, tempfile, zlib
from pathlib import Path
import numpy as np
base=Path("build/tier30/spann")
exp=Path("experiments/E010_partial-layout")
raw=exp/"results/partial-001/raw"
cfg=json.loads((raw.parent/"run.json").read_text())
sha=lambda x:hashlib.sha256(x).hexdigest()
for p,v in cfg["raw_sha256"].items():
    with open(p,"rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==v
for p,v in cfg["source_versions"].items():
    if p!="repository": assert sha(Path(p).read_bytes())==v
N=30000000
ids=np.fromfile(base/"posting_ids.i32","<i4")
off=np.load(base/"directory.npz")["record_offsets"].astype("i8")
t=np.load(base/"staged/p35.npz")
index,mask=t["selected_heads"],t["active"]
with tempfile.TemporaryDirectory() as folder:
    so=Path(folder)/"ref.so"
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared","experiments/E004_single-copy-layout/verification/independent.cpp","-o",str(so)],check=True)
    c=ct.CDLL(str(so))
c.assign_slots.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
c.assign_slots.restype=None
c.barrier.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
c.barrier.restype=ct.c_int64
slot=np.empty(N,"i4")
o=np.empty_like(slot)
c.assign_slots(N,ids.ctypes.data,off.ctypes.data,len(off)-1,o.ctypes.data,slot.ctypes.data)
assert sha(slot)==json.loads(Path("experiments/E004_single-copy-layout/results/layout-001/raw/input-sha256.json").read_text())["tuple-slot"]
pos=slot[ids]
plans=np.load(raw/"plans.npz")
a=plans["singleton"]
b=plans["prefix"]
d=plans["dense"]
x=y=0
for h in sorted(range(len(off)-1),key=lambda j:(int(off[j]-off[j+1]),j)):
    if min(x,y)==6000000: break
    start,stop=off[h:h+2]
    p=pos[start:stop]//4
    idx=np.argsort(p,kind="stable")
    p=p[idx]
    boundary=np.r_[True,p[1:]!=p[:-1],True]
    chosen=np.sort(idx[boundary[1:] & boundary[:-1]])+start
    m=min(6000000-x,len(chosen)//4*4)
    assert np.array_equal(a[x:x+m],chosen[:m])
    assert np.array_equal(b[x:x+m],np.arange(start,start+m))
    x+=m
    m=min(6000000-y,(stop-start)//4*4)
    assert np.array_equal(d[y:y+m],np.arange(start,start+m))
    y+=m
assert x==y==6000000
r=np.load(raw/"replay.npz")
maps=json.loads((raw/"mappings.json").read_text())
page,names,wait,hashes,spans=r["pages"],r["names"],r["wait_ms"],r["page_sha256"],r["address_spans"]
checks=0
with (raw/"addresses.z").open("rb") as f:
    for j,name in enumerate(names):
        if j<2:continue
        k=int((r["payload_bytes"][j]//1024)-N)
        sel=plans[str(name).rstrip("0123456789")][:k]
        loc=pos.copy()
        loc[sel]=np.arange(N,N+k,dtype="i4")
        back=np.empty(N+k,"i4")
        back[slot]=np.arange(N,dtype="i4")
        back[N:]=ids[sel]
        assert sha(loc)==maps[name]["pos"] and sha(back)==maps[name]["inverse"]
        assert np.array_equal(back[loc],ids)
        for i in sorted(set([0,46,105,223,255,256,357,511,int(page[:,j].argmax()),int(page[:,j].argmin())])):
            sl=slice(i*4,i*4+4)
            heads=np.unique(index[sl][mask[sl]])
            pages=np.unique(np.concatenate([loc[off[h]:off[h+1]]//4 for h in heads]))
            u,v=spans[i,j]
            f.seek(u)
            saved=np.cumsum(np.frombuffer(zlib.decompress(f.read(v-u)),"<i4"),dtype="i4")
            assert np.array_equal(pages,saved) and sha(pages)==hashes[i,j] and len(pages)==page[i,j]
            for q,depth in enumerate(r["depths"]):
                value=c.barrier(pages.ctypes.data,len(pages),int(depth))/3e6
                assert abs(value-wait[i,j,q])<1e-10
                checks+=1
        print(name,k,page[:,j].mean()/4,wait[:,j].mean(0),flush=True)
j=5
assert names[j]=="singleton10" and page[:,j].mean()<min(.95*page[:,1].mean(),page[:,j+1].mean(),page[:,j+2].mean())
w=np.random.default_rng(102601).multinomial(256,[1/256]*256,size=5000)
m=w@page.reshape(2,256,-1).mean(0)
print("heap tests",checks,"saved 10%",1-page[:,j].mean()/page[:,1].mean(),np.percentile(1-m[:,j]/m[:,1],[2.5,97.5]))
