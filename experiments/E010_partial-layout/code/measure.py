"""E010. First freeze copy plans from list contents, then replay fixed p35 addresses."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

import pages
from partial import apply_plan, plans, build
from run import EXP, E1, sha
sys.path.insert(0,str(E1/"code"))
from replay import FILE_SHA, SPANN, engine, ranges

E4=Path("experiments/E004_single-copy-layout/results/layout-001/raw")
E9=Path("experiments/E009_aligned-replica/results/paired-001/raw")
CFG=json.loads((EXP/"configs/partial.json").read_text())
N=CFG["base_vectors"]
BASE_HASH=json.loads((E4/"input-sha256.json").read_text())
MANIFEST={}


def record(path):
    h=sha(path)
    if str(path) in BASE_HASH:
        assert BASE_HASH[str(path)]==h
    MANIFEST[str(path)]={"sha256":h,"bytes":path.stat().st_size}
    return path


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def base_layout():
    directory=np.load(record(SPANN/"directory.npz"))
    ids=np.fromfile(record(SPANN/"posting_ids.i32"),"<i4")
    offsets=directory["record_offsets"].astype("i4")
    assert len(offsets)-1==CFG["head_count"] and len(ids)==offsets[-1]==CFG["logical_records"]
    assert np.array_equal(np.diff(offsets),directory["counts"])
    signatures=np.full(N,2**51-1,dtype="u8")
    for h in reversed(range(len(offsets)-1)):
        m=ids[offsets[h]:offsets[h+1]]
        signatures[m]=(signatures[m]>>17)|(h<<34)
    inverse=np.argsort(signatures,kind="stable").astype("i4")
    slot=np.empty_like(inverse)
    slot[inverse]=np.arange(N,dtype="i4")
    assert digest(slot)==BASE_HASH["tuple-slot"]
    pos=slot[ids]
    assert np.array_equal(inverse[pos],ids)
    print("E004 original slot hash matched",digest(slot),flush=True)
    for a in (pos,inverse,offsets):
        a.flags.writeable=False
    return ids,pos,inverse,offsets


def freeze(raw,pos,inverse,offsets):
    plan=plans(pos,offsets,N*max(CFG["pct"])//100)
    assert list(plan)==CFG["plans"]
    plan_meta={}
    for name,ix in plan.items():
        assert len(np.unique(ix))==len(ix)
        assert np.all((ix>=0)&(ix<len(pos)))
        heads=np.searchsorted(offsets,ix,side="right")-1
        assert np.all(heads.reshape(-1,4)==heads[::4,None])
        if name=="singleton":
            matched_heads=heads
        elif name=="prefix":
            assert np.array_equal(heads,matched_heads)
        for p in CFG["pct"]:
            n=N*p//100
            plan_meta[f"{name}{p}"]=dict(extra=n,sha256=digest(ix[:n]),heads=int(np.unique(heads[:n]).size))
    np.savez(raw/"plans.npz",**plan)
    (raw/"plans.json").write_text(json.dumps(plan_meta,indent=2)+"\n")
    print("Frozen without query inputs",plan_meta,flush=True)
    # Exercise public import path against the frozen nested-plan implementation.
    for p in CFG["pct"]:
        new_pos,new_inverse=build(pos,inverse,offsets,p)
        n=N*p//100
        idx=plan["singleton"][:n]
        assert len(new_inverse)==N+n and np.array_equal(new_inverse[:N],inverse)
        assert np.array_equal(new_pos[idx],np.arange(N,N+n,dtype="i4"))
        assert np.count_nonzero(new_pos!=pos)==n and np.array_equal(new_inverse[N:],inverse[pos[idx]])
        assert new_pos.dtype==new_inverse.dtype==np.int32
    return plan


def workload(offsets):
    prior=np.load(record(E4/"layout.npz"))
    aligned=np.load(record(E9/"aligned.npz"))
    pair=np.load(record(E9/"batches.npz"))
    route=np.load(record(SPANN/"staged/p35.npz"))
    truth=np.load(record(Path("build/laion-ivf/scale/data/30m.gt.npy")))[256:1280]
    perm=np.argsort(pair["data"][:,0])
    fields={k:v[perm] for k,v in zip(pair["columns"],pair["data"].T)}
    assert np.array_equal(fields["trace_index"],np.arange(512))
    answers=pair["ids"][perm]
    assert np.array_equal(answers[:,0],answers[:,1])
    assert np.array_equal(answers[:,0].reshape(-1,10),route["answers"])
    hits=(answers[:,0].reshape(2,1024,10,1)==truth[None,:,None,:]).any(-1).reshape(512,40).sum(1)
    assert np.array_equal(hits,fields["hits"]) and hits.mean()/40>=.95
    assert np.array_equal(route["data"][:,3],fields["route_ms"])
    assert np.array_equal(np.diff(aligned["offsets"]),(np.diff(offsets)+3)//4)
    assert np.array_equal(prior["depths"],CFG["qd"]) and np.array_equal(aligned["depths"],CFG["qd"])
    assert prior["names"][3]=="tuple"
    active=route["active"].reshape(512,4,35)
    ranks=route["selected_heads"].reshape(512,4,35)
    lists=[np.unique(h[a]).astype("i4") for h,a in zip(ranks,active)]
    assert np.array_equal(np.concatenate(lists),route["page_lists"])
    assert np.array_equal(np.diff(route["offsets"]),list(map(len,lists)))
    control=np.column_stack((fields["route_ms"],fields["old_ms"],fields["issue_ms"],fields["indirect_ms"]))
    return lists,hits,control,aligned,prior,pair["page_sha256"][perm]


def run(raw):
    assert os.getpriority(os.PRIO_PROCESS,0)>=15
    assert (CFG["channels"],CFG["units"],CFG["sense_us"],CFG["vector_bytes"],CFG["page_bytes"])==(16,20000,20,1024,4096)
    record(E4/"input-sha256.json")
    ids,pos,inverse,offsets=base_layout()
    plan=freeze(raw,pos,inverse,offsets)
    lists,hits,control,aligned,prior,old_digests=workload(offsets)
    names=["replica","tuple"]+[f"{m}{p}" for p in CFG["pct"] for m in plan]
    configs=[("replica",0),("tuple",0)]+[(m,p) for p in CFG["pct"] for m in plan]
    aligned_offsets=aligned["offsets"]
    shape=(len(lists),len(names))
    count=np.empty(shape,"i4")
    ptr=np.empty((*shape,2),"i8")
    fingerprints=np.empty(shape,"U64")
    waits=np.empty((*shape,len(CFG["qd"])),"f8")
    capacities=np.empty(len(names),"i8")
    same_as=np.empty(shape,"i4")
    mappings={}
    rate=CFG["gbs"]
    with tempfile.TemporaryDirectory(dir=raw) as tmp, (raw/"addresses.z").open("xb") as stream:
        time=engine(Path(tmp))
        assert FILE_SHA["generated:rates.cpp"]==BASE_HASH["generated:rates.cpp"]
        (raw/"manifest.json").write_text(json.dumps(dict(inputs=MANIFEST,simulator=FILE_SHA),indent=2)+"\n")
        for j,(mode,p) in enumerate(configs):
            if j==0:
                capacities[j]=int(aligned_offsets[-1])*4096
            else:
                n=N*p//100
                if j==1:
                    loc,back=pos,inverse
                else:
                    loc,back=apply_plan(pos,inverse,plan[mode][:n])
                assert np.array_equal(back[loc],ids) and np.array_equal(back[:N],inverse)
                assert np.count_nonzero(loc!=pos)==n and len(back)==N+n
                capacities[j]=len(back)*1024
                mappings[names[j]]=dict(pos=digest(loc),inverse=digest(back),records=len(loc),slots=len(back))
            cached={}
            for i,heads in enumerate(lists):
                key=heads.tobytes()
                if key in cached:
                    a=cached[key]
                    count[i,j]=count[a,j]
                    waits[i,j]=waits[a,j]
                    ptr[i,j]=ptr[a,j]
                    fingerprints[i,j]=fingerprints[a,j]
                    same_as[i,j]=a
                    continue
                cached[key]=i
                same_as[i,j]=i
                if j==0:
                    address=np.concatenate([np.arange(aligned_offsets[h],aligned_offsets[h+1],dtype="i4") for h in heads])
                else:
                    address=np.unique(np.concatenate([loc[offsets[h]:offsets[h+1]] for h in heads])//4)
                assert address[0]>=0 and address[-1]<capacities[j]//4096 and np.all(np.diff(address)>0)
                count[i,j]=len(address)
                ptr[i,j]=pages.save(stream,address)
                fingerprints[i,j]=digest(address)
                a,b=ranges(address,address+1)
                for k,qd in enumerate(CFG["qd"]):
                    waits[i,j,k]=time(a.ctypes.data,b.ctypes.data,len(a),qd,rate)/(3e6*rate)
            if j==0:
                assert np.array_equal(aligned["pages"],count[:,j])
                np.testing.assert_allclose(aligned["wait_ms"],waits[:,j],atol=1e-12,rtol=0)
            elif j==1:
                assert np.array_equal(fingerprints[:,j],old_digests)
                assert np.array_equal(prior["pages"][:,3],count[:,j])
                np.testing.assert_allclose(prior["wait_ms"][:,3],waits[:,j],atol=1e-12,rtol=0)
            print(names[j],"GiB",capacities[j]/2**30,"pages/q",count[:,j].mean()/4,
                  "wait us",waits[:,j].mean(0)*1000,"unique barriers",len(cached),flush=True)
    (raw/"mappings.json").write_text(json.dumps(mappings,indent=2)+"\n")
    np.savez_compressed(raw/"replay.npz",names=names,payload_bytes=capacities,depths=CFG["qd"],hits=hits,
                        address_spans=ptr,trace_index=np.arange(512),replay_source=same_as,pages=count,
                        wait_ms=waits,page_sha256=fingerprints,control_ms=control,
                        control_fields=["route_ms","old_ms","issue_ms","indirect_ms"])
    with (raw/"addresses.z").open("rb") as f:
        for i,j in np.ndindex(shape):
            row=pages.load(f,ptr[i,j])
            assert len(row)==count[i,j] and digest(row)==fingerprints[i,j]
    print("Reconstructed all 512 batches in each of",len(names),"layouts. Recall of archived outputs",hits.mean()/40)


if __name__=="__main__":
    run(Path(sys.argv[1]))
