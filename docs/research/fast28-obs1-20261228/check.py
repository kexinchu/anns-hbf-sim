"""Check exactly the five methods in the author-supplied PDF. No GPU work."""
from pathlib import Path
import csv, json, math, hashlib, sys
import numpy as np

here = Path(__file__).resolve().parent
fig = Path("paper/figures/recall-qps")
exp = Path("experiments/E057_tuned-recall/analysis")
index = Path("build/tier30/spann")
methods = dict(spann="SPANN", bang="BANG", ivf="IVF–RaBitQ", fusion="FusionANNS", rummy="RUMMY")
def read_csv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))
def record(p):
    return json.loads(Path(p).read_text())
def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def verify(p):
    p = Path(p)
    audit = record(p.parents[1]/"run.json")
    assert audit["status"] == "completed" and digest(p)==audit["raw_sha256"][str(p)]
    return p

def spann(row):
    # SPANN can store a vector in several lists. Deduplicate IDs over each batch.
    b = int(row["batch"])
    nheads = int(row["setting"].split("=")[1])
    with np.load(index/"directory.npz") as d, np.load(index/f"staged/p{nheads}.npz") as s, np.load(verify(row["source"])) as tr:
        h = s["selected_heads"][:1024,:nheads]
        active = s["active"][:1024]
        off, rec = d["offsets"], d["record_offsets"]
        ids = np.memmap(index/"posting_ids.i32",mode="r",dtype="<i4")
        assert len(ids)==rec[-1] and active.dtype==bool and active.shape==h.shape
        assert np.array_equal(d["counts"],np.diff(rec))
        counts = []
        for k, start in enumerate(range(0,1024,b)):
            keys = np.sort(h[start:start+b][active[start:start+b]])
            left, right = tr["list_cuts"][k:k+2]
            assert np.array_equal(tr["spans"][left:right],np.c_[off[keys],off[keys+1]-off[keys]])
            assert np.diff(rec)[keys].sum()==tr["scored_n"][k]
            pool = np.concatenate([ids[rec[i]:rec[i+1]] for i in np.unique(keys)])
            assert pool.min()>=0 and pool.max()<30_000_000
            counts.append(len(np.unique(pool)))
        return sum(counts)*1024

assert digest(fig/"recall-qps.pdf")=="821b14f3fdeeaa6e0db7d48d59ffbefd19f12e0b1c43c8319e965a18cc000c83"
rows=[r for r in read_csv(fig/"data.csv") if r["method"] in methods]
assert len(rows)==82
references={r["method"]:r for r in read_csv(exp/"anchors.csv")}
hist={r["method"]:r for r in read_csv(exp/"at95.csv")}
grid=read_csv(exp/"grid.csv")
out=[]
for key,name in methods.items():
    h=hist[key]
    actual=max((r for r in rows if r["method"]==key and int(r["hits"])>=9728),key=lambda r: float(r["qps"]))
    all_rows=[r for r in grid if r["method"]==key and r["status"]=="pass" and int(r["hits"])>=9728]
    best=max(all_rows,key=lambda r: float(r["qps"]))
    for field in ["point","setting","batch","hits","recall_at_10_pct","mean_ms","qps"]:
        assert actual[field]==best[field]==h[field]
    assert float(h["peak_gib"])<=7 and float(h["mean_ms"])<=10
    assert (key!="bang" or int(h["batch"])==160) and actual["frontier"]=="1"
    v=record(verify(h["clock"]))
    sec=v["wall"]/3e12
    qps=1024/sec
    active=v["wire_any_ps"]/1e12
    pct=active/sec*100
    assert math.isclose(qps,float(h["qps"])) and math.isclose(pct,float(h["hbf_any_pct"]))
    ref=references[key]
    old=record(verify(Path(ref["previous"]).with_suffix(".meta.json")))
    if key=="spann":
        assert h["point"]=="spann_p34" and ref["point"]=="spann_p35"
        assert spann(next(r for r in all_rows if r["point"]==ref["point"] and r["batch"]==ref["batch"]))==old["useful"]
        data=spann(h)
    else:
        assert h["point"]==ref["point"] and h["batch"]==ref["batch"]
        assert digest(h["clock"])==digest(verify(ref["previous"]))
        data=old["useful"]
        if key!="rummy":
            with np.load(verify(h["source"])) as tr:
                assert int(tr["useful_bytes"].sum())==data
        assert math.isclose(float(ref["useful_GBs"]),data/sec/1e9)
    assert data%1024==0 and data<=v["rx"] and 0<active<sec
    out.append(dict(method=name,point=h["point"],batch=h["batch"],recall_pct=h["recall_at_10_pct"],qps=qps,
        useful_bytes=data,wall_ms=sec*1000,transfer_ms=active*1000,transfer_pct=pct,
        effective_GBs=data/sec/1e9,useful_MB_per_query=data/1024/1e6,clock=h["clock"]))
    print(name,h["point"],round(qps),round(data/sec/1e9,2),round(pct,2),round(data/1024/1e6,6))
if sys.argv[1:]==["--export"]:
    with (here/"metrics.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
else:
    assert not sys.argv[1:]
assert read_csv(here/"metrics.csv")==[{k:str(v) for k,v in row.items()} for row in out]
print("PASS",len(rows),"plotted configurations,",len(out),"selected configurations")
