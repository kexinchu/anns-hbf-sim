"""Independent all-32-batch CPU verification of E020 owner vectors and isolated service."""
from budget import *
import ctypes as ct, os, subprocess, tempfile
HERE=E/"verification"
def compile_cpp(stem):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        so=Path(tmp)/"review.so"
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",str(HERE/(stem+".cpp")),"-o",str(so)],
                       check=True,env=dict(os.environ,TMPDIR=str(tmp)))
        return ct.CDLL(str(so))
def inputs():
    summary=json.loads((R/"raw/summary.json").read_text())["groups"]["64"]["batches"]
    src=D/"gpu-001/raw"
    idx=np.array([r["i"] for r in summary])
    trace=np.load(src/"trace.npz")["data"].astype("i8")
    assert np.array_equal(trace[idx,0]*1024+trace[idx,1],np.arange(0,2048,64))
    pages=np.memmap(src/"pages.i32","i4","r")
    return summary,trace,pages
def owner_path(i,key):
    return E/"results/owners-001/raw"/f"{i}.{key}"
def verify_isolated():
    order=E/"results/order-001"
    owners=E/"results/owners-001"
    rm=manifest(owners)
    om=manifest(order)
    verify(om,order/"raw/timing.csv")
    batches,trace,seq=inputs()
    marked=np.load(ROOT/"build/tier30/spann/staged/p35.npz")["active"]
    service={int(r["i"]):r for r in rows(order/"raw/timing.csv")}
    generated={r["i"]:r for r in json.loads((owners/"raw/summary.json").read_text())["batches"]}
    assert len(service)==len(generated)==len(batches)==32
    fn=compile_cpp("isolated").isolated
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*3
    fn.restype=ct.c_int64
    selected=pairs=pages=matched=0
    ticks=[0,0]
    for r in batches:
        i=r["i"];n=r["n"];a=trace[i,20]
        src=R/"raw"/f"64_{i}.npz"
        with np.load(src) as z:
            pos,ends=z["pos"],z["ends"]
        start=r["rep"]*1024+r["lo"]
        # Generate the query bitset directly per query slice, without a logical
        # owner-label scatter. All positions in one slice have the same bit,
        # so repeated indices can be assigned with ordinary indexed OR here.
        limits=np.r_[0,ends[marked[start:start+64].sum(1).cumsum()-1]]
        bitset=np.zeros(4*n,"u8")
        q=np.empty(len(pos),"u1")
        for j,(l,h) in enumerate(zip(limits,limits[1:])):
            bitset[pos[l:h]]|=np.uint64(1<<j)
            q[l:h]=j
        per=np.bitwise_count(bitset).reshape(n,4).sum(axis=1,dtype="i4")
        bits=(bitset.reshape(n,4)!=0).astype("u1")
        mask=bits@np.array([1,2,4,8],dtype="u1")
        lanes=np.ascontiguousarray(bits.sum(axis=1,dtype="u1"))
        for key,data in (("owners.u64",bitset),("mask.u8",mask),("pairs.i32",per),("query.u8",q)):
            path=owner_path(i,key)
            assert hashlib.sha256(data).hexdigest()==rm["raw_sha256"][str(path.relative_to(ROOT))]
            verify(rm,path)
        p=seq[a:a+n]
        path=order/"raw"/f"{i}.i32"
        verify(om,path)
        perm=np.fromfile(path,"i4")
        assert len(perm)==n and int(lanes.sum())==r["distinct"]==int(service[i]["selected"])
        assert int(per.sum())==generated[i]["pairs"]<=r["records"] and per.min()>=1
        for j,col in enumerate(("full_ticks","mask_ticks")):
            end=fn(n,p.ctypes.data,lanes.ctypes.data if j else None,perm.ctypes.data if j else None)
            assert end==int(service[i][col])
            ticks[j]+=end
        selected+=r["distinct"];pairs+=int(per.sum());pages+=n;matched+=1
        if matched%8==0:print(matched,pages,"isolated batches/pages",flush=True)
    assert (pages,selected,pairs)==(31143678,68008274,71473003)
    print("PASS full and masked service, mask permutation, bitmaps, query labels and pair counts.",
          "Total ms for 32 isolated batches",np.array(ticks)/3e9)
if __name__=="__main__":verify_isolated()
