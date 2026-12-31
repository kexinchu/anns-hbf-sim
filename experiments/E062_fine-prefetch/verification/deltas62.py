"""T231. Compare schedules, standardized HBM penalties and serial GPU bills."""
from tables62 import *
from statistics import mean

def deltas(rows,each):
    fields=("qps","mean_ms","p99_ms","useful_GBs","wire_GBs","any_pct","rx_front_us",
            "rx_score_us","rx_wait_us","rx_control_us","front_us","pre_us","post_us","fee_us","free_us",
            "loss_us","norm_loss_us","wait_us","score_us","cycle_us")
    lines=[]
    for a,x in sorted(rows.items()):
        if a=="base":continue
        peers=["base",x["fixed"]]
        if x["price"]=="cal":peers.extend(["cal-l16","cal-l48"])
        if x["price"] in ("cal","flat","zero"):
            peers.append("nom-"+a.split("-",1)[1])
        for n in dict.fromkeys(peers):
            if n==a or n not in rows: continue
            y=rows[n]
            rec=dict(candidate=a,reference=n)
            rec.update(gain_pct=100*(x["qps"]/y["qps"]-1),faster=int(x["qps"]>y["qps"]),
                       contention_down=int(x["loss_us"]<y["loss_us"]),mean_under_10ms=int(x["mean_ms"]<=10))
            for r in (0,1):
                rec[f"pass{r}_delta_qps"]=float(each[a,r]["qps"])-float(each[n,r]["qps"])
            for key in fields:rec[key]=x[key]-y[key]
            rec["lambda_change_us"]=rec["loss_us"]-rec["norm_loss_us"]
            assert abs(sum(rec[key] for key in ("rx_front_us","rx_score_us","rx_wait_us","rx_control_us")))<1e-7
            assert abs(rec["cycle_us"]-sum(rec[key+"_us"] for key in ("front","pre","post","fee","free","loss","wait")))<1e-7
            assert abs(rec["score_us"]-rec["free_us"]-rec["loss_us"])<1e-7
            lines.append(rec)
    with (V/"deltas.csv").open("w") as out:
        w=csv.DictWriter(out,fieldnames=list(lines[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(lines)
    return lines

def decisions(rows):
    results=[]
    for name,x in sorted(rows.items()):
        if x["mode"]=="fixed":continue
        hist=Counter()
        for rep in (0,1):
            here=RES/x["run"]/"raw"/name/f"r{rep}"
            for p,c in zip(read(here/"phase.csv"),ints(here/"caps.csv"),strict=True):
                if p["phase"]!="pre":continue
                hist.update(groups=1,over_cap=int(c["active"]>c["cap"]),
                            shrink_to_low=int(c["cap"]==x["low"]),next_ready=int(c["ready"]>0))
                if x["mode"].startswith("load"):
                    hist["ready_but_not_tightened"]+=int(c["ready"] and c["cap"]>x["low"])
        out=dict(name=name,groups=hist["groups"],next_ready=hist["next_ready"],shrink_to_low=hist["shrink_to_low"],
                 ready_but_not_tightened=hist["ready_but_not_tightened"],over_cap=hist["over_cap"])
        results.append(out)
    if results:
        with (V/"decisions.csv").open("w") as out:
            w=csv.DictWriter(out,fieldnames=list(results[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(results)

if __name__=="__main__":
    assert __debug__
    rows,each=audit("--final" in sys.argv)
    lines=deltas(rows,each)
    decisions(rows)
    finalists=[x for x in rows.values() if x["price"]=="cal" and x["mode"]!="fixed" and x["fee_ns"]==50 and x["mean_ms"]<=10]
    if finalists:
        winner=max(finalists,key=lambda x:x["qps"])
        for d in lines:
            if d["candidate"]==winner["name"]:print("delta",d)
    print("PASS",len(lines),"pairwise comparisons, ledger conservation and window checks")
