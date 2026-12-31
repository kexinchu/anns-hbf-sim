"""T036. Independent exact page, query, provenance and GPU allocation checks."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

E=Path("experiments/E016_batch-flow")
SP=Path("build/tier30/spann")
CFG=json.loads((E/"configs/grid.json").read_text())
RUN=E/"results/gpu-001"
M=1024
SIZES=(1,2,4,8,16,32,64)
WINDOWS=(1,2,3,4,6,8,12,16)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def npz(path):
    with np.load(path) as f:
        return dict(f)


def provenance(run):
    z=json.loads((run/"run.json").read_text())
    assert z["status"]=="completed" and z["exit_code"]==0
    assert z["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    checks={**z["source_versions"]["sha256"],**z["raw_sha256"],**z["dataset"].get("sha256",{})}
    for file,h in checks.items():
        if run.name=="smoke-001" and file.endswith("/code/bench.py"):
            file=E/"configs/smoke-001-bench.py"
        assert sha(file)==h,file
    if "page_image" in z["dataset"]:
        im=z["dataset"]["page_image"]
        stat=Path(im["path"]).stat()
        assert (stat.st_size,stat.st_mtime_ns)==(im["bytes"],im["mtime_ns"])
    print(run.name,"hashes",len(checks),flush=True)


def reconstruct():
    dirs=npz(SP/"directory.npz")
    off=dirs["record_offsets"]
    assert np.array_equal(np.diff(off),dirs["counts"])
    ids=np.fromfile(SP/"posting_ids.i32","<i4")
    assert len(ids)==off[-1]==82527928
    # Fill the packed owner triple in *increasing* head order with explicit
    # multiplicities, independently from the production reverse-shift encoder.
    owners=np.full(30000000,2**51-1,dtype=np.int64)
    number=np.zeros(len(owners),"u1")
    weights=np.array([1<<34,1<<17,1],np.int64)
    for h,(a,b) in enumerate(zip(off,off[1:])):
        part=ids[a:b]
        assert np.all(np.diff(part)>0)
        owners[part]-=((1<<17)-1-h)*weights[number[part]]
        number[part]+=1
    # Directory counts include the separate resident heads, whereas an HBF
    # owner triple only contains inverted-list references.
    assert np.all(number[dirs["heads"]]==0)
    number[dirs["heads"]]+=1
    np.testing.assert_array_equal(np.bincount(number),dirs["occurrences"])
    sorted_id=np.argsort(owners,kind="stable")
    pos=np.empty(len(owners),dtype="<i4")
    pos[sorted_id]=np.arange(len(pos),dtype="<i4")
    h=hashlib.sha256(pos).hexdigest()
    assert h==json.loads(Path("experiments/E004_single-copy-layout/results/layout-001/raw/input-sha256.json").read_text())["tuple-slot"]
    print("owner tuple positions matched",h,flush=True)
    return pos[ids],off


def load_run(run=RUN):
    z=npz(run/"raw/trace.npz")
    d=dict(zip(z["columns"],z["data"].T))
    p=np.memmap(run/"raw/pages.i32","<i4",mode="r")
    return z,d,p


def worksets(d):
    for b in SIZES:
        for split in range(1+(b>1)):
            mask=(d["b"]==b)&(d["split"]==split)
            ix=np.flatnonzero(mask)
            ordinal=(d["rep"][ix]*M+d["lo"][ix]).astype(int)
            order=np.argsort(ordinal)
            assert np.array_equal(ordinal[order],np.arange(0,2*M,b))
            yield b,split,ix[order].reshape(2,M//b)


def peak(d,fixed,idx,w):
    # The first 7.5M slot table and SQ, CQ, descriptor arrays remain resident.
    capacity=int(d["n"][idx].max())
    resident=int(max(d["peak"]))-sum(map(int,fixed))
    return (resident+w*capacity*4096+(w-1)*(30_000_000+capacity*(4+16+8)+(4<<20)))/2**30


def check():
    assert CFG["batch"]==list(SIZES) and CFG["window"]==list(WINDOWS)
    assert (CFG["queries"],CFG["passes"],CFG["probes"],CFG["vram_gib"],CFG["slot_limit"])==(1024,2,35,7,2**20)
    provenance(E/"results/smoke-001")
    provenance(RUN)
    z,d,p=load_run()
    assert z["data"].shape==(6080,22)
    assert np.all(np.diff(d["epoch"])>0)
    assert np.all(d["peak"]<=7<<30)
    assert d["n"].max()<=CFG["slot_limit"]
    np.testing.assert_array_equal(z["fixed_buffers"],[2**32,512<<20,30000000*4,64<<20])
    assert np.array_equal(d["offset"],np.r_[0,np.cumsum(d["n"])[:-1]])
    assert len(p)==d["n"].sum()
    for key in ["route1","map1","sq1","cq","score"]:
        assert np.all(np.isfinite(d[key])&(d[key]>0))
    for key in ["route2","map2","sq2"]:
        assert np.all(np.where(d["split"]==1,d[key]>0,d[key]==0))
    qoffs=np.r_[0,np.cumsum(d["b"].astype(int))]
    assert len(z["answer"])==len(z["live_heads"])==len(z["live_active"])==qoffs[-1]==13*2048
    trace=npz(SP/"staged/p35.npz")
    truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    pos,off=reconstruct()
    ranks=trace["selected_heads"]
    active=trace["active"]
    unique_slots=[np.unique(np.concatenate([pos[off[h]:off[h+1]] for h in hs[mask]])) for hs,mask in zip(ranks,active)]
    page_b1=[np.unique(v//4) for v in unique_slots]
    mark=np.zeros(7500000,dtype=bool)
    ref=npz(Path("experiments/E009_aligned-replica/results/paired-001/raw/batches.npz"))
    ref_hash=ref["page_sha256"][np.argsort(ref["data"][:,0])]
    groups=list(worksets(d))
    assert sum(len(ix.ravel()) for _,_,ix in groups)==len(d["lo"])
    recorded={}
    for b,split,ix in groups:
        for repeat,indices in enumerate(ix):
            hits=0
            for i in indices:
                lo=int(d["lo"][i])
                start=repeat*M+lo
                stop=start+b
                row=slice(qoffs[i],qoffs[i+1])
                ans=z["answer"][row]
                assert np.array_equal(ans,trace["answers"][start:stop])
                correct=(ans[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum()
                assert int(d["hits"][i])==correct
                hits+=int(correct)
                diff=sum(not np.array_equal(np.sort(x[a]),np.sort(y[m]))
                     for x,a,y,m in zip(ranks[start:stop],active[start:stop],z["live_heads"][row],z["live_active"][row]))
                assert diff==d["diff"][i]
                selected=ranks[start:stop][active[start:stop]]
                assert d["lists"][i]==len(selected)
                assert d["records"][i]==(off[selected+1]-off[selected]).sum()
                # Independently combine B1 sets. Verify the exact first
                # publication and all newly required pages in the second one.
                half=start+b//2 if split else stop
                first=np.unique(np.concatenate(page_b1[start:half]))
                at=int(d["offset"][i])
                n=int(d["n"][i])
                assert len(first)==d["first"][i] and np.array_equal(first,p[at:at+len(first)])
                if split:
                    second=np.unique(np.concatenate(page_b1[half:stop]))
                    mark[first]=True
                    novel=second[~mark[second]]
                    mark[first]=False
                    assert np.array_equal(novel,p[at+len(first):at+n])
                    assert recorded[repeat,lo,b]==(n,d["distinct"][i])
                else:
                    assert n==len(first)
                    assert len(np.unique(np.concatenate(unique_slots[start:stop])))==d["distinct"][i]
                    recorded[repeat,lo,b]=(n,d["distinct"][i])
                    if b==4:
                        assert hashlib.sha256(first).hexdigest()==ref_hash[start//4]
            assert hits==9735
        valid=[w for w in WINDOWS if peak(d,z["fixed_buffers"],ix,w)<=7]
        print("B",b,"split",split,"queries differing",int(d["diff"][ix].sum()),"max pages",int(d["n"][ix].max()),
              "W1/W2 GiB",*[round(peak(d,z["fixed_buffers"],ix,w),5) for w in [1,2]],"eligible VRAM",valid,flush=True)
    print("all",len(p),"page IDs matched; 26,624 ordered answers, 19,470/20,480 hits per path",flush=True)


if __name__=="__main__":
    check()
