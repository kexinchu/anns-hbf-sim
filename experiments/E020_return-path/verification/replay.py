"""T053 per-page reference replay drivers. Inputs are immutable archived schedules."""
from isolated import *
from functools import lru_cache

HZ=3_000_000_000
def ticks(z):return np.rint(np.asarray(z)*HZ).astype("i8")
def pointer(*args):return [None if x is None else x.ctypes.data for x in args]
def check_stats(actual,tab):
    np.testing.assert_array_equal(actual[[6,7,8]],tab[[6,7,8]])
    checked=np.array([0,1,2,3,4,5,9])
    np.testing.assert_allclose(actual[checked],tab[checked]*HZ,atol=1,rtol=2e-14)

@lru_cache(maxsize=2)
def arrays(rep):
    batches,trace,seq=inputs()
    index=np.array([r["i"] for r in batches if r["rep"]==rep])
    assert len(index)==16
    pgs=np.concatenate([seq[trace[i,20]:trace[i,20]+trace[i,13]] for i in index])
    offsets=np.r_[0,trace[index,13].cumsum()].astype("i4")
    demand=np.concatenate([np.fromfile(R/"raw"/f"64_{i}.i32","i4") for i in index])
    pairs=np.concatenate([np.fromfile(owner_path(i,"pairs.i32"),"i4") for i in index])
    widths=np.concatenate([np.bitwise_count(np.fromfile(owner_path(i,"mask.u8"),"u1")) for i in index])
    assert len(pgs)==len(pairs)==len(demand)==len(widths)==offsets[-1] and widths.dtype==np.uint8
    assert (pairs<=demand).all() and np.all(pairs>=widths)
    return index,offsets,pgs,demand,pairs,widths

@lru_cache(maxsize=1)
def library():
    lib=compile_cpp("trace")
    lib.stream_trace.argtypes=[ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int64]+[ct.c_void_p]*2+[ct.c_int]
    lib.buffer_trace.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*3
    lib.stream_trace.restype=lib.buffer_trace.restype=None
    return lib

@lru_cache(maxsize=2)
def contiguous(rep):
    # Span from the lowest touched row to the highest touched row inclusive.
    lookup=np.zeros(16,dtype="u1")
    for mask in range(1,16):
        rows=[k for k in range(4) if mask>>k&1]
        lookup[mask]=max(rows)-min(rows)+1
    return np.concatenate([lookup[np.fromfile(owner_path(i,"mask.u8"),"u1")] for i in arrays(rep)[0]])

def check_direct(rep,extra_us,fifo_mib,data,stats,work,mode="mask",fee_ps=0):
    labels,off,pgs,_,pairs,width=arrays(rep)
    n=len(labels)
    assert np.array_equal(data[:,0],labels)
    pub=ticks(data[:,3])
    targets=np.ascontiguousarray(work,dtype="f8")
    assert targets.shape==pub.shape==(16,)
    out=np.zeros((n,8),"i8")
    totals=np.zeros(10,"i8")
    lanes=None if mode=="full" else contiguous(rep) if mode=="span" else width
    library().stream_trace(n,int(fifo_mib*1024),extra_us,*pointer(off,pgs,lanes,pairs,pub,targets),
                           int(ticks(data[:,9].max())),*pointer(out,totals),fee_ps)
    np.testing.assert_array_equal(out[:,:5],ticks(data[:,[4,5,6,7,11]]))
    np.testing.assert_array_equal(out[:,5:7],data[:,12:14])
    np.testing.assert_array_equal(out[:,7],np.diff(off))
    check_stats(totals,stats)
    return int(totals[8])

def check_buffered(rep,extra_us,masked,data,stats):
    labels,off,pgs,demand,_,width=arrays(rep)
    n=len(labels)
    by_batch=np.vstack([data[data[:,0]==i] for i in labels])
    assert np.array_equal(by_batch[:,1],np.tile([0,1],n))
    log=[]
    for g,row in enumerate(by_batch):
        if g%2==0:log.append((ticks(row[4]),0,g))
        for j in (1,2,3):log.append((ticks(row[j+7]),j,g))
    callbacks=np.array(sorted(log),dtype="i8")
    out=np.zeros((2*n,8),"i8")
    totals=np.zeros(10,"i8")
    lanes=contiguous(rep) if masked=="span" else width if masked else None
    library().buffer_trace(n,2048*256,extra_us,*pointer(off,pgs,lanes,demand),
                           len(log),*pointer(callbacks,out,totals))
    np.testing.assert_array_equal(out[::2,0],ticks(by_batch[::2,5]))
    np.testing.assert_array_equal(out[:,1],ticks(by_batch[:,6]))
    np.testing.assert_array_equal(out[:,2:6],by_batch[:,[25,13,24,15]])
    f,b=ticks(by_batch[:,16]),ticks(by_batch[:,17])
    extra=np.floor((out[:,7]-out[:,6])*(1.-f/b)+.5).astype("i8")
    np.testing.assert_array_equal(extra,ticks(by_batch[:,12]))
    check_stats(totals,stats)
    return int(totals[8])

def legacy():
    old=np.load(P/"E019_continuous-feed/results/factor-001/raw/timelines.npz")
    key="continuous_reserve_64_2048_4096"
    count=0
    for rep in (0,1):
        x=old[key]
        t=x[np.isin(x[:,0],arrays(rep)[0])]
        count+=check_buffered(rep,0,False,t,old[key+"_stats"][rep])
    print("PASS E019 full-page anchor",count,"pages")
def selected(run,keys):
    raw=E/"results"/run/"raw"
    trace=np.load(raw/"timeline.npz")
    tests=rows(raw/"grid.csv")
    if keys==["best"]:
        winners={}
        for x in tests:
            if x["status"]!="ok":continue
            mode=x["path"]
            if mode not in winners or float(x["qps"])>float(winners[mode]["qps"]):winners[mode]=x
        keys=[x["key"] for x in winners.values()]
    total=0
    for x in tests:
        key=x["key"]
        if keys and key not in keys:continue
        a=trace[key];st=trace[key+"_stat"];meta=trace[key+"_inputs"]
        path=x["path"];extra=int(x["readout_us"]);fifo=int(x["fifo_mib"])
        kind="span" if path.endswith("span") else "full" if path.endswith("full") else "mask"
        for rep,t in enumerate(np.split(a,2)):
            if path in ("full","mask","span"):
                total+=check_buffered(rep,extra,False if kind=="full" else kind,t,st[rep])
            else:
                work=np.split(meta[:,6],2)[rep]
                total+=check_direct(rep,extra,fifo,t,st[rep],work,kind)
        print("PASS",key,total,"cumulative physical page requests",flush=True)
    assert total and set(keys)<={x["key"] for x in tests}
if __name__=="__main__":
    if len(sys.argv)==1:legacy()
    else:selected(sys.argv[1],sys.argv[2:])
