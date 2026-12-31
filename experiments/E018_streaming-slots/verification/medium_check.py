"""Validate compressed occupancy ledgers and replay selected page streams by heap."""
from t045_common import *
import sys
sys.path.insert(0,str(PREV/"verification"))
from ticks_check import heap_landings  # T040 independent heap implementation

T=3_000_000_000
WIDTH=750_000

def occupied_ledger(ends):
    # Distribute each of the 4096 ticks to its enclosing interval(s).
    j=(ends-4096)//WIDTH
    nxt=np.maximum(ends-(j+1)*WIDTH,0)
    current=np.zeros((int(ends[-1])-1)//WIDTH+1,"i8")
    np.add.at(current,j,4096-nxt)
    cross=nxt>0
    np.add.at(current,j[cross]+1,nxt[cross])
    return np.r_[0,current.cumsum()]

def media(verify=False):
    out={}
    if verify:
        mapped={g:np.memmap(OLD/k/"raw/pages.i32","i4","r") for g,k in RUNS.items()}
        original={g:np.load(PREV/"results/cache-001/raw"/(k+".npz"))["C_ticks"] for g,k in RUNS.items()}
        data={g:group_data(g) for g in RUNS}
        wanted={}
        # One early full segment and the final ragged segment at the two
        # predeclared sizes. Full-batch clocks are also compared to E017.
        for g,b in [("geometric",64),("boundary",48)]:
            _,idx,_=data[g]
            wanted.update({(g,idx[b][0,0],128):0,(g,idx[b][0,1],512):0,(g,idx[b][1,-1],256):-1})
    samples=0
    for run in ("slabs-001","whole-001"):
        meta=json.loads((raw(run)/"slabs.json").read_text())
        assert (meta["ticks_per_ms"],meta["bin_ticks"],meta["write_ticks"])==(T,WIDTH,4096)
        z=dict(np.load(raw(run)/"slabs.npz"))
        parts=[]
        for j,(n,end) in enumerate(zip(z["pages"],z["duration"])):
            busy=z["busy"][z["ptr"][j]:z["ptr"][j+1]]
            if verify:
                dt=np.diff(busy)
                assert busy[0]==0 and busy[-1]==n*4096
                assert len(dt)==(end+WIDTH-1)//WIDTH and end>=60_064_000+n*4096
                assert min(dt)>=0 and max(dt)<=WIDTH and dt[-1]<=end-(len(dt)-1)*WIDTH
            t=np.arange(len(busy),dtype="i8")*WIDTH
            t[-1]=end
            parts.append((int(n),float(end)/T,t/T,busy/T))
        for gno,i,mib,start,count in z["keys"]:
            g=list(RUNS)[gno]
            key=g,i,mib
            assert key not in out
            ids=z["refs"][start:start+count]
            out[key]=[parts[j] for j in ids]
            if not verify:continue
            d=data[g][0][i]
            offset,n=d[20],d[13]
            pg=mapped[g][offset:offset+n]
            if len(ids)==1:assert z["duration"][ids[0]]==original[g][i]
            w=mib*256
            assert len(ids)==(n+w-1)//w
            for j,num in enumerate(ids):
                a=pg[j*w:(j+1)*w]
                assert len(a)==z["pages"][num]
                assert hashlib.sha256(a).digest()==z["sha256"][num].tobytes()
            if key in wanted:
                j=wanted.pop(key)%len(ids)
                k=ids[j]
                payload=pg[j*w:(j+1)*w]
                ends=heap_landings(payload,len(payload),0)
                assert ends[-1]==z["duration"][k]
                assert np.array_equal(occupied_ledger(ends),z["busy"][z["ptr"][k]:z["ptr"][k+1]])
                samples+=len(ends)
        if verify:print(run,"unique",len(parts),"references",len(z["refs"]),"occupancy samples",len(z["busy"]),flush=True)
    if verify:
        assert not wanted
        print("PASS batched sizes",len(out),"independent heap pages",samples,flush=True)
    return out
if __name__=="__main__":media(True)
