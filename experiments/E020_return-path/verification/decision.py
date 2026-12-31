"""Check gating, exact matched controls, metadata ledger sums and arithmetic sensitivity."""
from budget import *
def metadata():
    table=rows(E/"analysis/metadata.csv")
    v={(x["category"],x["component"]):x for x in table}
    assert len(v)==len(table)
    checks=dict(metadata={"common","scheduling","topk"},vector_payload={"payload"},
                metadata_plus_payload={"common","scheduling","topk","payload"},
                including_query={"common","scheduling","topk","payload","query"},
                common={"common"},path_metadata={"scheduling","topk"})
    lines=list(table[0])[2:]
    assert len(lines)==18
    for case in lines:
        for key,parts in checks.items():
            value=sum(float(x[case]) for x in table if x["category"] in parts)
            assert abs(float(v["subtotal",key][case])-value)<3e-8
            if ("matched_delta_vs_full",key) in v:
                full="full_"+case.split("_",1)[1]
                assert abs(float(v["matched_delta_vs_full",key][case])-value+float(v["subtotal",key][full]))<3.e-8
        word=float(v["wire","HBF_payload_excluded_from_totals"][case])
        assert abs(1.e6*float(v["subtotal","vector_payload"][case])-
                   (0 if case.startswith("direct") else 68008274 if case.startswith("landed") else 80870579)*1024/2048
                   -(0 if case.startswith("direct") else word*1.e6))<.0021
    print("PASS arithmetic across",len(lines),"metadata columns. No hardware traffic counters.")
def decide():
    main=rows(E/"results/primary-001/raw/grid.csv")
    fine=rows(E/"results/detail-001/raw/grid.csv")
    select=lambda entries:max([r for r in entries if float(r["mean_ms"])<=10 and float(r["vram_gib"])<=7 and float(r["recall"])>=.95],key=lambda x:float(x["qps"]))
    full,mask,span,direct,engine=[select(z for z in main if z["path"]==m) for m in ("full","mask","span","direct","engine")]
    extra=select(z for z in fine if z["policy"]=="fine")
    assert full["key"]=="full_main_0_0_0_1"
    assert all(float(r["recall"])==19470/20480 for r in main+fine)
    assert float(mask["qps"])<1.05*float(full["qps"]) and float(direct["useful_gbs"])<1000
    assert float(engine["useful_gbs"])>1000 and float(extra["useful_gbs"])<1000
    trace=np.load(E/"results/detail-001/raw/timeline.npz")
    orig=np.load(E/"results/primary-001/raw/timeline.npz")
    for z in fine:
        if not z["path"].startswith("landed_"):continue
        for tag in ("","_stat","_inputs"):
            np.testing.assert_array_equal(trace[z["key"]+tag],orig[direct["key"]+tag])
    print("PASS gate H026 failed, H027 failed")
    for x in (full,mask,span,direct,extra,engine):
        print(x["key"],"vs full %",100*(float(x["qps"])/float(full["qps"])-1),
              "QPS, useful, mean, p99",*[round(float(x[k]),4) for k in ("qps","useful_gbs","mean_ms","p99_ms")])
    source={r["key"]:r for r in main+fine+rows(E/"results/bounds-001/raw/grid.csv")}
    table=E/"analysis"
    published=rows(table/"sweep.csv");chosen=rows(table/"selection.csv")
    assert len(published)==len(source)==96 and {x["key"] for x in published}==set(source)
    names={x["label"]:x["key"] for x in chosen}
    assert len(chosen)==len(names)==10
    for label,r in zip(("full","mask","span","direct","fine","engine"),(full,mask,span,direct,extra,engine)):
        assert names[label]==r["key"]
    for x in published+chosen:
        r=source[x["key"]]
        for key,val in r.items():
            if key in ("key","path","policy","status"):assert val==x[key]
            else:assert np.isclose(float(val),float(x[key]),rtol=1.e-11)
        expected={label:(float(r[k])/float(base[k])-1)*100 for label,k,base in
                  (("gain_pct","qps",full),("qps0_gain_pct","qps0",full),("qps1_gain_pct","qps1",full),("vs_mask_pct","qps",mask))}
        expected.update(saved_batch_us=float(full["batch_us"])-float(r["batch_us"]),
                        saved_payload_pct=100*(1.-float(r["hbm_payload_MB_q"])/float(full["hbm_payload_MB_q"])))
        for k,z in expected.items():assert np.isclose(float(x[k]),z,atol=1.e-9)
        assert x["over_1000"]==str(float(r["useful_gbs"])>1000 and r["status"]=="ok")
    limits=json.loads((table/"limits.json").read_text())
    assert limits["H026"] is limits["H027"] is False
    assert limits["main_pass"]==21 and limits["detail_pass"]==62
    budget=next(x for x in rows(E/"verification/budget.csv") if x["b"]=="64")
    for key,f in (("needed_qps","min_qps_1TB"),("effective_MB_q","unique_MB_q"),("allowed_us_per_batch","allow_batch_us")):
        assert abs(limits[key]-float(budget[f]))<1.e-8
    u=68008274*1024
    assert abs(limits["needed_Gpairs"]-71473003*1000/u)<1.e-8
    assert abs(limits["needed_Mpages"]-31143678*1.e6/u)<1.e-8
    assert abs(64.e6/float(full["qps"])-64.e6/float(mask["qps"])-limits["mask_net_us"])<1.e-8
    print("PASS 96 sweep rows, 10 selections and decision limits")
if __name__=="__main__":metadata();decide()
