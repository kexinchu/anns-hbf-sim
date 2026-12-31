"""Independently separate strategy gain from controller-price exposure."""
from audit56 import per_pass,totals,check_setup
from base56 import V,RUNS,load
from functools import lru_cache
import csv


@lru_cache(None)
def outcome(name):
    case,=[q.parent for q in RUNS.glob(f"*/raw/{name}/config.json") if load(q)["backend"]=="calendar"]
    cfg=load(case/"config.json")
    check_setup(case,cfg)
    return [per_pass(case,cfg,r,False) for r in range(2)]


def result(name,r):
    samples=outcome(name)
    return totals(samples if r=="pooled" else [samples[r]])[0]


def main():
    ledger=[]
    for r in (0,1):
        def output(run,case):
            receipt=load(RUNS/run/"raw"/case/f"r{r}/receipt.json")
            return {p.split("/")[-1]:h for p,h in receipt["outputs"].items()}
        c=output("control-001","basex2")
        v=output("phase-001","phase1600")
        assert {k for k in c if c[k]==v[k]}=={"ack.u32","ack_dt.u32","stats.json"}
        print("PASS 1.6ns vs same-priced control pass",r,"different issue times, identical ACK sequence/times and statistics")

    for a,b in [("basex2","base"),("guard2400w75","base"),("guard2400w75","basex2"),
                 ("guard2400w75","matchguard2400w75"),("phase2000","base"),("phase4800","base"),
                 ("guard2400w75x0","base"),("guard2400w75x7","base"),("guard2400w75x20","base"),
                 ("basexguard","base"),("guard2400w75xpaired","base"),("guard2400w75xpaired","basexguard"),
                 ("basexphase","base"),("phase2000xpaired","base"),("phase2000xpaired","basexphase")]:
        for r in (0,1,"pooled"):
            x=result(a,r)
            y=result(b,r)
            sel=("qps","useful_GBs","any_pct","active_GBs","mean_ms","p99_ms","cycle_us","contention_us",
                 "wait_us","control_us","rx_front_us","rx_pre_us","rx_post_us","rx_fee_us","rx_score_us","rx_wait_us")
            changes={key:x[key]-y[key] for key in sel}
            z=dict(case=a,reference=b,rep=r,**changes)
            assert abs(z["cycle_us"]-sum(z[k] for k in ("contention_us","wait_us","control_us")))<1e-8
            assert abs(sum(z[k] for k in z if k.startswith("rx_")))<1e-8
            ledger.append(z)
            if r=="pooled":
                print(f"{a} minus {b} QPS {z['qps']:+.5f}, cycle {z['cycle_us']:+.6f} us,"
                      f" HBM {z['contention_us']:+.6f}, wait {z['wait_us']:+.6f},"
                      f" controls {z['control_us']:+.6f}, writes during fee {z['rx_fee_us']:+.6f}")
    with (V/"deltas.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=ledger[0])
        writer.writeheader()
        writer.writerows(ledger)


if __name__=="__main__":
    assert __debug__
    main()
