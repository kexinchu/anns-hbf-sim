"""Release audit for E019. Recompute rankings and the predeclared gates independently."""
from grid_check import *
from pathlib import Path

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def provenance(names):
    seen={}
    snapshots={digest(p):p for p in (E/"configs/versions").glob("*") if p.is_file()}
    for n in names:
        m=json.loads((raw(n).parent/"run.json").read_text())
        assert m["status"]=="completed" and m["exit_code"]==0
        assert m["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
        for paths in [m["source_versions"]["sha256"],m["dataset"]["sha256"],m["raw_sha256"]]:
            for file,h in paths.items():
                p=Path(file)
                if p not in seen:seen[p]=digest(p)
                if seen[p]!=h:
                    assert h in snapshots,(n,p,h)
                    seen[snapshots[h]]=h
        if "fixture" in m["environment"]:
            p,size,t=m["environment"]["fixture"]
            st=Path(p).stat()
            assert st.st_size==size and st.st_mtime_ns==t
    print("verified",len(seen),"SHA256 files across",len(names),"registered runs",flush=True)

def choose(entries):
    return min((r for r in entries if float(r["mean_ms"])<=10 and float(r["vram_gib"])<=7),
               key=lambda r:(float(r["total_ms"]),float(r["pool_mib"])))

def all_tables():
    area=E/"analysis"
    runs=["ordered-001","matched-001","arrival-001"]
    combined={r["ref_key"]:r for name in runs for r in csvrows(raw(name)/"grid.csv")}
    assert len(combined)==300
    primary=csvrows(area/"primary.csv")
    assert len(primary)==len(combined)
    for x in primary:
        official=combined[x["ref_key"]]
        assert x["mode"]==official["mode"] and x["status"]==official["status"]
        compare({k:float(v) for k,v in official.items() if k not in ("mode","status","ref_key")},x,x["ref_key"])
    paired=csvrows(E/"verification/baseline.csv")
    for src,field in (("winners.csv",None),("by_pool.csv","pool_mib"),("by_grain.csv","grain_mib")):
        for x in csvrows(area/src):
            selected=[r for r in combined.values() if float(r["b"])==float(x["b"]) and r["mode"]==x["mode"]
                      and (not field or float(r[field])==float(x[field]))]
            assert x["ref_key"]==choose(selected)["ref_key"]
    valid=csvrows(raw("audit-001")/"grid.csv")
    for x in valid:
        key=x["ref_key"]
        assert x==combined[key]
        source=np.load(raw("arrival-001")/"timelines.npz")
        rerun=np.load(raw("audit-001")/"timelines.npz")
        assert all(np.array_equal(source[k],rerun[k]) for k in (key,key+"_stats"))
    expanded={**combined,**{r["ref_key"]:r for r in csvrows(raw("refine-001")/"grid.csv")}}
    assert len(expanded)==408
    for src in ("deltas.csv","same_pool.csv","refined.csv"):
        for x in csvrows(area/src):
            b=int(float(x["b"]))
            standard=next(r for r in paired if int(r["b"])==b and r["variant"]=="stream_4gib")
            whole=next(r for r in paired if int(r["b"])==b and r["variant"]=="whole_4gib")
            options=expanded if src=="refined.csv" else combined
            current=options[f"{x['mode']}_{b}_{int(float(x['grain_mib']))}_{int(float(x['pool_mib']))}"]
            new={k:float(v) for k,v in current.items() if k not in ("mode","status","ref_key")}
            if src=="same_pool.csv":assert new["grain_mib"]==2048 and new["pool_mib"]==4096
            else:assert current==choose([r for r in options.values() if int(r["b"])==b and r["mode"]==x["mode"]])
            compare({k:v for k,v in new.items() if k in x},x,(src,x["mode"],b))
            check=dict(delta_pct=(new["qps"]/float(standard["qps"])-1)*100,
                       vs_whole_pct=(new["qps"]/float(whole["qps"])-1)*100,
                       saved_idle_us=float(standard["idle_ms"])*1000-new["idle_us"],
                       added_contention_us=new["contention_us"]-float(standard["contention_ms"])*1000,
                       added_overhead_us=new["overhead_us"]-float(standard["overhead_ms"])*1000,
                       net_us=(2_048_000/float(standard["qps"])-new["total_ms"])*1000/new["batches"])
            for j in (0,1):
                check[f"pass{j}_pct"]=100*(new[f"qps{j}"]/float(standard[f"qps{j}"])-1)
            compare(check,x,(src,x["mode"],b))
            assert abs(check["net_us"]-check["saved_idle_us"]+check["added_contention_us"]+check["added_overhead_us"])<1e-4
    for b in (48,64):
        pool=[r for r in combined.values() if int(r["b"])==b and r["mode"]=="arrival"]
        best=choose(pool)
        gate=next(r for r in csvrows(E/"verification/gates.csv") if int(r["b"])==b)
        bits=next(r for r in paired if int(r["b"])==b and r["variant"]=="stream_4gib")
        full=next(r for r in csvrows(area/"ceilings.csv") if int(float(r["b"]))==b)
        roof=[r for r in csvrows(raw("roof-001")/"roof.csv") if int(r["b"])==b]
        receive_ms=sum(float(r["ms"]) for r in roof)
        check=dict(byte_ratio=float(bits["useful_pct"])/100,receive_useful=float(bits["receive_useful_gbs"]),
                   all_ready_wire=sum(int(r["pages"]) for r in roof)*4096/receive_ms/1e6,
                   all_ready_useful=sum(int(r["distinct"]) for r in roof)*1024/receive_ms/1e6,
                   free_gpu_useful=float(gate["no_media_no_extras_useful_gbs"]),actual_useful=float(best["useful_gbs"]))
        compare(check,full,b)
        assert float(best["qps"])<float(gate["H024_min_qps"])
        assert all(float(z["useful_gbs"])<1000 for z in pool)
        print("B",b,best["ref_key"],"delta %",100*(float(best["qps"])/float(bits["qps"])-1),
              "effective GB/s",best["useful_gbs"],flush=True)
    print("PASS rankings, paired deltas, audit, ceilings. H024 and H025 both fail.")

def controls():
    small={r["ref_key"]:r for r in csvrows(raw("sensitivity-001")/"grid.csv")}
    assert len(small)==8
    for r in csvrows(E/"analysis/sensitivity.csv"):
        v=small.pop(r["ref_key"])
        assert (r["mode"],r["status"])==(v["mode"],v["status"])
        compare({k:float(z) for k,z in v.items() if k not in ("ref_key","mode","status")},r,v["ref_key"])
    assert not small
    fixed=np.load(raw("ordered-001")/"timelines.npz")
    cross=np.load(raw("factor-001")/"timelines.npz")
    segmented=np.load(OLD/"results/sim-001/raw/timelines.npz")
    factors=csvrows(raw("factor-001")/"grid.csv")
    for group,b in (("boundary",48),("geometric",64)):
        q={x["mode"]:float(x["qps"]) for x in factors if int(x["b"])==b}
        y=segmented[f"{group}_{b}_2_2048_stream_2"]
        x=cross[f"drain_reserve_{b}_2048_4096"]
        assert np.array_equal(y[:,[0,1,16,17]],x[:,[0,1,14,15]])
        error=abs(y[:,[2,3,4,7,8,9,10,11,12,14]]-x[:,[2,3,4,6,7,8,9,10,11,12]]).max()
        assert error<.000020   # 20 ns over a complete pass
        for suffix in ("","_stats"):
            assert np.array_equal(fixed[f"ordered_{b}_2048_4096{suffix}"],cross[f"continuous_page_{b}_2048_4096{suffix}"])
        print("B",b,"drain+reserve versus E018 max latency delta, ns",error*1e6,
              "barrier removal at fixed reservations, %",100*(q["continuous_reserve"]/q["drain_reserve"]-1),
              "page allocation at continuous issue, %",100*(q["continuous_page"]/q["continuous_reserve"]-1))
    print("PASS eight controls, E018 paired timing within 20 ns and continuous-page bitwise match")
if __name__=="__main__":
    all_tables()
    controls()
    if "--hashes" in sys.argv:provenance(sorted(x.name for x in (E/"results").iterdir() if (x/"run.json").exists()))
