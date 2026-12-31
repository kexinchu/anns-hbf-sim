"""Check occupancy durations and disjoint RX segments independent of simulator summaries."""
from base62 import *
from statistics import mean
from math import isclose

def check(file):
    book=read(E/"cal"/file)
    assert len(book)==6
    for row in book:
        c=RES/row["run"]/"raw"/row["name"]
        fields=Counter()
        blocks=0
        for r in (0,1):
            g=ints(source(c/f"r{r}/groups.csv"))
            cells=read(source(c/f"r{r}/phase.csv"))
            assert all(a["first"]<a["ready"]<=a["start"]<a["end"] for a in g)
            blocks+=len(g)
            for pre,post,key in (("first","ready","fill_us"),("ready","start","queued_us"),("start","end","compute_us"),("first","end","held_us")):
                fields[key]+=sum(v[post]-v[pre] for v in g)
            fields["first_fill_us"]+=sum(q["ready"]-q["first"] for q in g if q["group"]==0)
            fields["wall"]+=g[-1]["end"]
            fields["admit_to_first"]+=sum(x["ready"]-x["admit"] for x in g if x["group"]==0)
            fields["publish_to_first"]+=sum(x["ready"]-x["publish"] for x in g if x["group"]==0)
            fields["admit_to_all"]+=sum(max(x["ready"] for x in g if x["batch"]==b)-next(x["admit"] for x in g if x["batch"]==b) for b in range(16))
            for x in cells:
                fields[{"front":"rx_route_us","score":"rx_score_us"}.get(x["phase"],"rx_other_us")]+=int(x["rx"])
        assert fields["held_us"]==fields["fill_us"]+fields["compute_us"]+fields["queued_us"]
        assert fields["rx_route_us"]+fields["rx_score_us"]+fields["rx_other_us"]==2*N*4096
        qps=2048*TPS/fields.pop("wall")
        assert int(row["blocks"])==blocks and isclose(float(row["qps"]),qps,rel_tol=1e-11)
        print(row["name"],"mean from admission to first, from front to first, admission to all (us)",*[round(fields.pop(col)/96e6,5) for col in ("admit_to_first","publish_to_first","admit_to_all")])
        for k,v in fields.items():
            expected=v/3e6/(32 if k.startswith("rx_") or k=="first_fill_us" else blocks)
            assert isclose(expected,float(row[k]),abs_tol=1e-8)
        print(row["name"],"QPS",round(qps,2),"mean held and mean queued us/block",
              round(float(row["held_us"]),4),round(float(row["queued_us"]),4),"mean total RX us/batch",round(N*4096/48e6,4))
    print("PASS",len(book),"occupancy and RX reconciliations")
if __name__=="__main__":
    assert __debug__
    check("blocks.csv")
    check("priced.csv")
