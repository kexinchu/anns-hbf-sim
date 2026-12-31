"""Read-only cross-check of published tables, without replaying ticks-001."""
from pathlib import Path
from collections import Counter
import csv, json, hashlib
import numpy as np

E=Path(__file__).resolve().parents[1]
A=E/"analysis"
runs=["sweep-001","ticks-001"]
ident=lambda x:(x["group"],x["method"],int(x["b"]),int(x["w"]))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def same(a,b):
    assert np.isclose(float(a),float(b),rtol=1e-9,atol=1e-9),(a,b)
def raw(run):return E/"results"/run/"raw"

def policy(run):
    meta=json.loads((raw(run).parent/"run.json").read_text())
    assert meta["status"]=="completed" and meta["exit_code"]==0
    for path,dig in meta["raw_sha256"].items():
        with open(path,"rb") as fp:assert hashlib.file_digest(fp,"sha256").hexdigest()==dig
    return {(ident(x),x["mode"]):x for x in read(raw(run)/"policies.csv")}

def main():
    old,new=map(policy,runs)
    lines=np.load(raw("ticks-001")/"timelines.npz")
    p={ident(x):x for x in read(A/"primary.csv")}
    wins={ident(x):x for x in read(A/"best.csv")}
    gates={(x["run"],x["group"]):x for x in read(A/"gates.csv")}
    assert len(wins)==6 and len(p)==158 and len(gates)==4
    assert {k for k,m in new if m=="main"}==set(p)
    report=(A/"tables.md").read_text()
    for key,z in p.items():
        g,m,b,w=key
        archived=new[key,"main"]
        for k,v in archived.items():
            t="archive_p99_ms" if k=="p99_ms" else k
            if k in ("group","mode","method","status"):assert z[t]==v
            else:same(z[t],v)
        line=lines[f"{g}_{m}_b{b}_w{w}"]
        # Materialize each query's batch by integer division. Include the tail.
        dt=(line[:,:,7]-line[:,:,0])[:,np.arange(1024)//b]
        same(dt.mean(),z["mean_ms"])
        same(np.quantile(dt,.99),z["query_p99_ms"])
        same(2_048_000/line[:,-1,7].sum(),z["qps"])
        for j in (0,1):
            same(dt[j].mean(),z["mean"+str(j)])
            same(1_024_000/line[j,-1,7],z["qps"+str(j)])
        flags=[]
        if float(z["vram_gib"])>7:flags.append("memory")
        if dt.mean()>10:flags.append("mean")
        assert z["status"]==("+".join(flags) or "ok")
        same(z["recall"],19470/20480)
        same(float(z["wire_gbs"])/30,z["write_duty_pct"])
        same(100*float(z["useful_gbs"])/float(z["wire_gbs"]),z["useful_share_pct"])
        same(2048*float(z["pages_q"])*4096/line[:,:,11].sum()/1e6,z["wire_when_serving"])
        same(sum(float(z[x+"_pct"]) for x in ("residual","other_gpu","core_free","contention","idle")),100)
        assert z["e016_status"]==old[key,"legacy"]["status"]
        for k in ["qps","mean_ms"]:same(z["e016_"+k],old[key,"legacy"][k])
        same(z["conservative_qps"],old[key,"main"]["qps"])
        for alt in "no_media independent host_half device_half serial_mix compute_only mem_only slow_hbm delay oracle".split():
            ref=old if alt in ("no_media","independent") else new
            if alt=="delay" and m!="early":assert z[alt+"_qps"]==""
            else:same(z[alt+"_qps"],ref[key,alt]["qps"])
    print("status",Counter(x["status"] for x in p.values()))
    for run,archive in zip(runs,(old,new)):
        for group in ("geometric","boundary"):
            gate=gates[run,group]
            best=[]
            for method in ("serial","prefetch","early"):
                feasible=[z for (k,m),z in archive.items() if m=="main" and k[:2]==(group,method)
                          and float(z["mean_ms"])<=10 and float(z["vram_gib"])<=7]
                winner=min(feasible,key=lambda z:float(z["run0_ms"])+float(z["run1_ms"]))
                best.append(float(winner["qps"]))
                same(best[-1],gate[method])
                if run=="ticks-001":
                    key=ident(winner)
                    z=wins[key]
                    assert p[key]==z
                    text=f"|{key[2]} × {key[3]}|{float(z['vram_gib']):.3f}|{float(z['qps0']):,.0f} / {float(z['qps1']):,.0f}|{float(z['qps']):,.0f}|{float(z['mean_ms']):.3f} / {float(z['query_p99_ms']):.3f}|{float(z['useful_gbs']):.1f} / {float(z['wire_gbs']):.1f}|"
                    assert text in report
                    print(key,text,"idle + contention",z["idle_pct"],z["contention_pct"])
            gains=[100*(best[j+1]/best[j]-1) for j in (0,1)]
            for j,(tag,goal) in enumerate((("H020",10),("H021",5))):
                same(gains[j],gate[tag+"_pct"])
                assert gate[tag+"_pass"]==str(gains[j]>=goal)
            print(run,group,"QPS",best,"gains",gains)
    print("PASS 158 primary, 6 winners, 4 gates")
if __name__=="__main__":main()
