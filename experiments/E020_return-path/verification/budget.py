"""T053 independent lower bounds for fixed SPANN work. CPU, no production imports.

Run under the E020 verifier lock at repository root. Output is small CSV on
stdout. The source is packed per-list record positions, not a timing table.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np

E=Path(__file__).resolve().parents[1]
ROOT=E.parents[1]
P=E.parent
R=P/"E019_continuous-feed/results/refs-001"
S=P/"E017_accelerator-scaling/results/ticks-001"
D=P/"E016_batch-flow/results"
def verify(src,p):
    with p.open("rb") as fd:
        h=hashlib.file_digest(fd,"sha256").hexdigest()
    assert h==src["raw_sha256"][str(p.relative_to(ROOT))],p
def manifest(folder):
    m=json.loads((folder/"run.json").read_text())
    assert m["status"]=="completed" and m["exit_code"]==0
    return m
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def demand(positions,ends,n,heads):
    # Each set bit represents one distinct 1 KiB vector on a particular page.
    counts=np.bincount(positions,minlength=4*n).reshape(n,4)
    assert (counts.sum(1)>0).all()
    per_page=np.count_nonzero(counts,axis=1)
    hist=np.bincount(per_page,minlength=5)
    assert hist[0]==0 and hist.sum()==n
    # Exact query-vector pairs keep different queries to one vector distinct.
    qid=np.repeat(np.arange(len(heads),dtype="i4"),heads)
    assert len(qid)==len(ends) and ends[-1]==len(positions)
    qid=np.repeat(qid,np.diff(np.r_[0,ends]))
    assert len(heads)*n*4<2**31
    unique_pairs=np.unique(qid*(n*4)+positions).size
    return counts.sum(1),hist,int(per_page.sum()),unique_pairs

def reconstruct():
    rm=manifest(R)
    verify(rm,R/"raw/summary.json")
    groups=json.loads((R/"raw/summary.json").read_text())["groups"]
    verify(manifest(S),S/"raw/projections.npz")
    model=np.load(S/"raw/projections.npz")
    active=np.load(ROOT/"build/tier30/spann/staged/p35.npz")["active"]
    mnames=list(model["columns"])
    previous=rows(P/"E019_continuous-feed/results/factor-001/raw/grid.csv")
    for b,path in ((48,"edge-001"),(64,"gpu-001")):
        spec=groups[str(b)]
        src=D/path
        verify(manifest(src),src/"raw/trace.npz")
        trace=np.load(src/"raw/trace.npz")["data"].astype("i8")
        ix=np.flatnonzero((trace[:,3]==0)&(trace[:,22 if b==48 else 2]==b))
        ix=ix[np.argsort(trace[ix,0]*1024+trace[ix,1])]
        assert np.array_equal(ix,[r["i"] for r in spec["batches"]])
        assert trace[ix,16].sum()==19470 and trace[ix,2].sum()==2048
        seq=np.memmap(src/"raw/pages.i32","i4","r")
        hist=np.zeros(5,dtype="i8")
        logical=unique=unique_pairs=0
        for i,row in zip(ix,spec["batches"]):
            f=R/"raw"/f"{b}_{i}.npz"
            verify(rm,f)
            with np.load(f) as z:
                positions,ends,ref=(z[k] for k in ("pos","ends","count"))
            rep,lo,size=trace[i,:3]
            assert (rep,lo,size)==(row["rep"],row["lo"],row["b"])
            q=rep*1024+lo
            n=int(trace[i,13])
            pages=seq[trace[i,20]:trace[i,20]+n]
            assert np.all(pages[1:]>pages[:-1]) and hashlib.sha256(pages).hexdigest()==row["page_sha256"]
            assert ref.size==n and np.all(ref>0) and len(positions)==trace[i,15]==row["records"]
            assert np.array_equal(ref,np.fromfile(R/"raw"/f"{b}_{i}.i32","i4"))
            counts,distribution,v,pairs=demand(positions,ends,n,active[q:q+size].sum(1))
            assert np.array_equal(counts,ref) and v==trace[i,21]==row["distinct"]
            assert v<=pairs<=len(positions)
            hist+=distribution
            logical+=len(positions)
            unique+=v
            unique_pairs+=pairs
        mq=2048
        ns=len(ix)
        pages=int(hist.sum())
        assert int(hist@np.arange(5))==unique
        # Decimal MB per request. Arithmetic identities count payload operations.
        F,U,L,Q=np.array([4096*pages,1024*unique,1024*logical,1024*unique_pairs],float)/(mq*1e6)
        pr={k:model[spec["group"]][ix,mnames.index(k)] for k in mnames}
        np.testing.assert_allclose(pr["read_mb"],trace[ix,15]*.001040)
        hot=pr["hot_old"]*(14.56128/67)
        assert np.allclose(hot,pr["core_free"])  # zero scoring HBM cost leaves this floor
        np.testing.assert_allclose(pr["first"]+pr["second"],pr["route"]+pr["map_sq"])
        np.testing.assert_allclose(pr["post"],pr["cq"]+pr["merge"])
        control=10.+1000*np.mean(pr["route"]+pr["map_sq"]+pr["cq"]+pr["merge"])
        free=1000*pr["core_free"].mean()
        budget=U*mq/ns  # decimal 1 TB/s moves exactly 1 MB per microsecond
        old=next(r for r in previous if r["mode"]=="continuous_reserve" and int(r["b"])==b)
        overhead=float(old["overhead_us"])
        old_us=float(old["total_ms"])*1000/ns
        assert abs(control+free-float(old["base_us"]))<1e-8
        yield dict(b=b,batches=ns,pages=pages,logical=logical,unique=unique,query_vector_pairs=unique_pairs,
             **{f"page_rows_{j}":hist[j] for j in range(1,5)},page_MB_q=F,unique_MB_q=U,
             logical_MB_q=L,pair_MB_q=Q,full_logical_MB_q=F+L,full_distinct_MB_q=F+U,
             mask_logical_MB_q=U+L,mask_distinct_MB_q=2*U,write_saving_pct=100*(1-U/F),
             combined_saving_pct=100*(1-(U+L)/(F+L)),amplification=L/U,
             read_meta_MB_q=logical*16/(1e6*mq),min_qps_1TB=1e6/U,allow_batch_us=budget,
             control_us=control,full_free_us=free,hot_only_us=1000*hot.mean(),
             no_score_raw_gbs=1000*budget/control,no_hbm_raw_gbs=1000*budget/(control+hot.mean()*1000),
             free_raw_gbs=1000*budget/(control+free),after_control_us=budget-control,
             after_hot_us=budget-control-free,overhead_old_us=overhead,
             keep_all_old_extras_no_score_gbs=1000*budget/(control+overhead),
             after_control_and_old_extras_us=budget-control-overhead,
             old_wall_us=old_us,cut_old_us=old_us-budget,cut_old_pct=100*(1-budget/old_us),
             hbm_full_logical_gbs=4800*U/(F+L),hbm_mask_logical_gbs=4800*U/(U+L),
             receiver_full_gbs=3000*U/F,receiver_mask_gbs=3000.,
             sense_gbs=4096*U/F,write_1TB_full_gbs=1000*F/U,read_1TB_logical_gbs=1000*L/U)
if __name__=="__main__":
    result=list(reconstruct())
    assert result[0]["logical"]==result[1]["logical"] and result[0]["query_vector_pairs"]==result[1]["query_vector_pairs"]
    writer=csv.DictWriter(sys.stdout,fieldnames=result[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
