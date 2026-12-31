"""Differential physical replay given only the GPU's external action times.

Run with a registered run ID and optional selectors, e.g.
  physical.py ordered-001 best
  physical.py audit-001 all
No simulator code or shared object from the benchmark is loaded.
"""
from baseline import E, IN, csvrows, verify_path
from pathlib import Path
import ctypes as ct, os, sys, subprocess, tempfile, json
import numpy as np
HERE=E/"verification"
T=3_000_000_000

def inputs(b):
    rid="edge-001" if b==48 else "gpu-001"
    path=IN/rid/"raw"
    z=np.load(path/"trace.npz")
    d=z["data"].astype("i8")
    idx=np.flatnonzero((d[:,3]==0)&(d[:,22 if b==48 else 2]==b))
    idx=idx[np.argsort(d[idx,0]*1024+d[idx,1])].reshape(2,-1)
    assert np.array_equal(d[idx,1],np.tile(np.arange(0,1024,b),(2,1)))
    return path,d,idx

def compile_heap():
    with tempfile.TemporaryDirectory(dir=HERE) as p:
        so=Path(p)/"review.so"
        env=dict(os.environ,TMPDIR=str(HERE))
        subprocess.run(["g++","-std=c++17","-shared","-fPIC","-O3",str(HERE/"hardware.cpp"),"-o",str(so)],check=True,env=env)
        run=ct.CDLL(str(so)).physical
        run.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*4
        run.restype=None
        return run

def ticks(x):return np.rint(x*T).astype("i8")

def run_point(heap,run,z,row,short=False):
    key=row["ref_key"]
    b=int(row["b"]);grain=int(row["grain_mib"])*256;capacity=int(row["pool_mib"])*256
    policy={"ordered":0,"drain_page":10,"drain_reserve":11,
            "continuous_page":0,"continuous_reserve":21}.get(row["mode"],1)
    path,d,idx=inputs(b)
    seq=np.memmap(path/"pages.i32","i4",mode="r")
    total=0
    for rep,ids in enumerate(idx):
        if rep and short:continue
        n=d[ids,13]
        off=np.r_[0,n.cumsum()].astype("i4")
        boundaries=np.r_[0,((n+grain-1)//grain).cumsum()].astype("i4")
        addresses=np.concatenate([seq[d[i,20]:d[i,20]+d[i,13]] for i in ids])
        counts=np.concatenate([np.fromfile(E/f"results/refs-001/raw/{b}_{i}.i32","i4") for i in ids])
        assert len(addresses)==len(counts)==off[-1]
        a=z[key]
        a=a[np.isin(a[:,0],ids)]
        by_index=np.vstack([a[a[:,0]==i] for i in ids])
        assert len(by_index)==boundaries[-1]
        callbacks=[]
        def tick(y):return int(round(float(y)*T))
        for k,(lo,stop) in enumerate(zip(boundaries,boundaries[1:])):
            callbacks.append((tick(by_index[lo,4]),0,k,lo,0))
            for g in range(lo,stop):
                callbacks.extend([(tick(by_index[g,8]),1,k,g,0),(tick(by_index[g,9]),2,k,g,0),
                                  (tick(by_index[g,10]),3,k,g,int(by_index[g,14]))])
        callbacks=np.array(sorted(callbacks),dtype=np.int64)
        groups=np.zeros((len(a),8),dtype=np.int64)
        state=np.zeros(10,dtype=np.int64)
        check_all=run.name.startswith("audit")
        order=np.empty(len(addresses),dtype="i4") if check_all else None
        heap(len(ids),grain,capacity,policy,off.ctypes.data,boundaries.ctypes.data,
             addresses.ctypes.data,counts.ctypes.data,len(callbacks),callbacks.ctypes.data,
             groups.ctypes.data,state.ctypes.data,order.ctypes.data if check_all else None)
        np.testing.assert_array_equal(groups[boundaries[:-1],0],ticks(by_index[boundaries[:-1],5]))
        np.testing.assert_array_equal(groups[:,1],ticks(by_index[:,6]))
        np.testing.assert_array_equal(groups[:,[2,3,4,7]],by_index[:,[25,13,24,15]])
        free,busy=ticks(by_index[:,16]),ticks(by_index[:,17])
        predicted=np.floor((1.-free/busy)*(groups[:,6]-groups[:,5])+.5).astype(np.int64)
        np.testing.assert_array_equal(predicted,ticks(by_index[:,12]))
        reported=z[key+"_stats"][rep].copy()
        reported[[0,1,2,3,4,5,9]]*=T
        np.testing.assert_allclose(state,reported,atol=1.,rtol=2e-14)
        if check_all:
            for i,lo,hi in zip(ids,off,off[1:]):
                exact=np.fromfile(run/"raw"/f"{b}_{i}.i32","i4")
                assert np.array_equal(order[lo:hi],exact)
        print(key,rep,"pages",off[-1],"groups",len(groups),"dynamic permutation",check_all,flush=True)
        total+=off[-1]
    return total

def test(runid,mode):
    heap=compile_heap()
    run=E/"results"/runid
    src=run/"raw"
    verify_path(run,src/"grid.csv");verify_path(run,src/"timelines.npz")
    z=np.load(src/"timelines.npz")
    rows=csvrows(src/"grid.csv")
    if mode in ("best","quick"):
        rows=[max((r for r in rows if int(r["b"])==b and r["status"]=="ok"),
                  key=lambda r:(float(r["qps"]),-int(r["pool_mib"]))) for b in (48,64)]
        if mode=="quick":rows=rows[:1]
    elif mode!="all":
        rows=[r for r in rows if r["ref_key"] in mode.split(",")]
    assert rows
    n=sum(run_point(heap,run,z,r,mode=="quick") for r in rows)
    print("PASS independently checked",n,"physical requests")
if __name__=="__main__":test(*sys.argv[1:])
