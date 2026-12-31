"""Replay all-addresses-ready, unlimited slots, using the independent heap."""
from physical import *
if __name__=="__main__":
    run=E/"results/roof-001"
    verify_path(run,run/"raw/roof.csv")
    heap=compile_heap()
    table=csvrows(run/"raw/roof.csv")
    assert len(table)==4
    for b in (48,64):
        path,d,ix=inputs(b)
        pages=np.memmap(path/"pages.i32","i4",mode="r")
        n=0;ticks_sum=0
        for rep,idx in enumerate(ix):
            x=next(r for r in table if int(r["b"])==b and int(r["rep"])==rep)
            address=np.concatenate([pages[d[i,20]:d[i,20]+d[i,13]] for i in idx])
            size=len(address);end=int(x["ticks"])
            assert size==int(x["pages"]) and d[idx,21].sum()==int(x["distinct"])
            ref=np.ones(size,dtype="i4")
            bo=np.array([0,size],"i4");go=np.array([0,1],"i4")
            updates=np.array([[0,0,0,0,0],[end,3,0,0,size]],"i8")
            state=np.zeros(10,"i8");group=np.zeros(8,"i8")
            heap(1,size,size,1,bo.ctypes.data,go.ctypes.data,address.ctypes.data,ref.ctypes.data,2,
                 updates.ctypes.data,group.ctypes.data,state.ctypes.data,None)
            assert group[1]==end and state[8]==size and state[7]==20000 and state[9]==size*4096
            np.testing.assert_allclose([float(x[k]) for k in ("ms","wire_gbs","useful_gbs")],
                [end/T,size*4096*T/end/1e6,int(d[idx,21].sum())*1024*T/end/1e6],atol=1e-10)
            n+=size;ticks_sum+=end
        print("PASS B",b,n,"pages, GB/s wire, useful",n*4096*T/ticks_sum/1e6,int(d[ix,21].sum())*1024*T/ticks_sum/1e6,flush=True)
