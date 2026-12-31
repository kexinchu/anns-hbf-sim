"""T029, CPU checks only. No import from E013 execution or analysis code."""
import ctypes as C
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from addresses import order,D,V,T,P

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def provenance(run):
    r=json.loads((D/"results"/run/"run.json").read_text())
    assert r["experiment_id"]=="E013" and r["run_id"]==run and r["status"]=="completed" and r["exit_code"]==0
    assert r["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    hashes={**r["source_versions"]["sha256"],**r["dataset"]["sha256"],**r["raw_sha256"]}
    for p,h in hashes.items():
        assert sha(p)==h,p
    img=r["dataset"]["page_image"]
    t=Path(img["path"]).stat()
    assert (img["bytes"],img["mtime_ns"])==(t.st_size,t.st_mtime_ns)
    return len(hashes)


def receiver():
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        lib=Path(tmp)/"verify.so"
        subprocess.run(["g++","-O3","-fPIC","-shared","-std=c++17","-Wall","-Werror",
                        str(V/"receiver.cpp"),"-o",str(lib)],check=True)
        fn=C.CDLL(str(lib)).verify_delivery
        fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int64]
        fn.restype=C.c_int64
        return fn


ARMS=["full","single","mask0","mask10","mask20"]
QDS=[512,4096,20000]
ref=np.load(V/"references.npz")
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
hist=ref["hist"]
hashes=ref["hashes"]
commands=ref["commands"]
ground=truth.reshape(256,4,10)
f=receiver()


def examine(run,n):
    count=provenance(run)
    z=dict(np.load(D/"results"/run/"raw/batches.npz"))
    assert z["arms"].tolist()==ARMS and z["depths"].tolist()==QDS
    idx=order(n)
    x=z["data"]
    assert np.isfinite(x).all() and x.shape==(10*n,22)
    np.testing.assert_array_equal(idx,x[:,:6])
    assert np.all(x[:,13:]>0)
    i=idx[:,0]
    arm=idx[:,3]
    assert np.all(np.diff(np.sort(z["ids"],axis=-1),axis=-1)>0)
    np.testing.assert_array_equal(z["ids"],T["answers"].reshape(512,4,10)[i])
    score=[sum(len(set(a).intersection(b)) for a,b in zip(answer,ground[j%256])) for j,answer in zip(i,z["ids"])]
    np.testing.assert_array_equal(x[:,6],score)
    np.testing.assert_array_equal(x[:,6:8],T["data"][i,2:4])
    cols=np.array([0,1,1,5,8])
    np.testing.assert_array_equal(z["capacity_pages"]*4096,P["payload_bytes"][cols])
    np.testing.assert_array_equal(x[:,8],P["pages"][i,cols[arm]])
    np.testing.assert_array_equal(x[:,9],commands[i,arm])
    expect=hashes[i,arm]
    np.testing.assert_array_equal(z["hashes"][:,[0,2]],expect[:,[0,2]])
    if n==256:
        np.testing.assert_array_equal(z["hashes"][:,1],expect[:,1])
    np.testing.assert_array_equal(x[:,8],hist[i,arm].sum(1))
    nchunks=hist[i,arm]@np.arange(1,5)
    np.testing.assert_array_equal(x[:,12],nchunks)
    distinct=hist[i,2]@np.arange(1,5)
    np.testing.assert_array_equal(x[:,10],distinct)
    assert np.all(nchunks>=distinct) and np.all(nchunks<=x[:,8]*4)
    rate=np.sort(x[:,17:20],axis=1)[:,1]
    ticks=np.rint(rate*3_000_000_000/nchunks).astype("i8")
    np.testing.assert_array_equal(x[:,11],ticks)
    assert x[:,-1].max()<=7*2**30
    times=z["media_ms"]
    assert times.shape==(10*n,2,3) and np.all(times[:,1]>=times[:,0]-1e-10)
    normal=arm<2
    np.testing.assert_allclose(times[normal,0],P["wait_ms"][i[normal],arm[normal]],rtol=0,atol=1e-10)
    # Every byte of a serialized receive must fit after the first sense.
    assert np.all(times[:,1,:]+1e-10>=(.02+ticks*nchunks/3e9)[:,None])
    # Every page occupies a credit until the sink. Even a singleton page needs a 20us sense.
    assert np.all(times[:,1,:]+1e-10>=np.ceil(x[:,8:9]/QDS)*.02)
    matched=0
    sent=0
    for j in np.flatnonzero(np.isin(i,ref["points"])):
        uid=f"{i[j]}_{arm[j]}"
        page=ref["p_"+uid]
        masks=ref["m_"+uid]
        for k,q in enumerate(QDS):
            for direct,step in enumerate((0,ticks[j])):
                v=f(page.ctypes.data,masks.ctypes.data,len(page),q,int(step))
                assert abs(v-times[j,direct,k]*3e9)<.0001,(run,j,k,step,v,times[j,direct,k])
                matched+=1
                sent+=len(page)
    sort=np.argsort(i*5+arm)
    columns={name:values[sort].reshape(-1,5) for name,values in zip(z["columns"],x.T)}
    summary=dict(sha_checked=count,observations=10*n,page_mask_pairs=10*n,
                 command_hashes=10*n if n==256 else 0,independent_timing_barriers=matched,pages_replayed=sent,
                 peak_gib=x[:,-1].max()/2**30,hit_total_per_arm=int(np.sum(score)//5))
    return summary,columns,times[sort].reshape(2*n,5,2,3),z["capacity_pages"]


def main():
    total={}
    for run,n in [("smoke-001",4),("paired-001",256)]:
        if run=="paired-001" and "--smoke" in sys.argv:
            break
        total[run],data,time,capacity=examine(run,n)
        print(run,total[run],flush=True)
    if "--smoke" not in sys.argv:
        (V/"escrow.json").write_text(json.dumps(total,indent=2)+"\n")
        np.savez(V/"verified.npz",**data,wait=time,capacity=capacity)


if __name__=="__main__":
    main()
