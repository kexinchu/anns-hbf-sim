"""T231 billing and optimistic cap independent of either backend or admission policy."""
from cal62 import *
from collections import defaultdict
from math import isclose

def charge(kind,rep):
    if kind=="base":
        return old_prices(rep)
    assert kind in {"nom","zero","fees"}
    return [x for x in ints(PRICE/(kind+".csv")) if x["rep"]==rep]

def piece(total,lo,hi,den):
    return round(Fraction(hi*total,den))-round(Fraction(lo*total,den))

def reconstruct():
    assert manifest(PRICE.parent)["status"]=="completed"
    for file,h in load(PRICE/"inputs.json").items():assert digest(ROOT/file)==h
    trials=controls(GPU)
    obs=measured(SCORE)
    allstats=read(PRICE/"deltas.csv")
    assert len(allstats)==32
    fields=defaultdict(list)
    for r in (0,1):
        old=old_prices(r)
        full={name:charge(name,r) for name in ("nom","zero","fees")}
        assert all(len(rows)==713 for rows in full.values())
        for b in range(16):
            calc=allstats[16*r+b]
            small=[v for v in spec(64) if v["batch"]==b]
            orig=old[3*b:3*b+3]
            n=len(small)
            base=sum(x["free_ticks"] for x in orig)
            qs=[obs[64,r,b,j] for j in range(n)]
            t0=sum(obs[4,r,b,j] for j in range(3))
            t1=sum(qs)
            modeled=round(base*max(1,t1/t0))
            def raw(k,t):
                return sum(trials[k,r,b,j,t][1] for j in range(3 if k==4 else n))
            delta=median(raw(64,t)-raw(4,t) for t in range(6))
            proj=max(0,delta*14.56128/67000)
            price=max(proj,2*(n-3))
            inc=0
            for j,item in enumerate(small):
                order=item["epoch"]-1
                p=orig[item["within"]//262144]
                low=item["within"]%262144
                high=low+item["pages"]
                assert high<=p["pages"]
                fixed=dict(rep=r,batch=b,group=j,pages=item["pages"],
                           front_ticks=orig[0]["front_ticks"] if j==0 else 0,
                           post_ticks=orig[-1]["post_ticks"] if j==n-1 else 0)
                for key in ("busy_ticks","free_ticks","pre_ticks","publish_ticks"):
                    fixed[key]=piece(p[key],low,high,p["pages"])
                assert fixed==full["nom"][order]
                free=round(modeled*sum(qs[:j+1])/t1)-round(modeled*sum(qs[:j])/t1)
                busy=max(free,fixed["busy_ticks"])
                inc+=busy-fixed["busy_ticks"]
                for tag,reg in [("fees",price),("zero",proj)]:
                    pre=fixed["pre_ticks"]+piece(round(reg*3e6),j,j+1,n)
                    expected=dict(fixed,pre_ticks=pre,free_ticks=free,busy_ticks=busy)
                    assert expected==full[tag][order],(r,b,j,tag,expected,full[tag][order])
            stats=dict(rep=r,batch=b,groups=n,k4_score_ms=t0,k64_score_ms=t1,ratio=t1/t0,
                       extra_free_us=(modeled-base)/3e6,raw_control_ns=delta,control_est_us=proj,
                       control_us=price,extra_busy_us=inc/3e6)
            for key,x in stats.items():
                assert isclose(float(calc[key]),x,rel_tol=1e-10,abs_tol=1e-9)
                if key not in ("rep","batch"):fields[key].append(x)
    s=load(PRICE/"summary.json")
    for key,vals in fields.items():
        assert isclose(float(s[key]),mean(vals),rel_tol=1e-10,abs_tol=1e-9)
        print(key,"mean/median/min/max",*(round(v,7) for v in (mean(vals),median(vals),min(vals),max(vals))))
    assert s["charged_memory_bytes"]==load(SCORE/"stats.json")["peak_bytes"]+load(GPU/"checks.json")["bytes_used"]+40*2**20
    print("K64 slower in",sum(v>1 for v in fields["ratio"]),"/32; measured control exceeds 2 us floor in",
          sum(c>2*(n-3) for c,n in zip(fields["control_est_us"],fields["groups"])),"/32")
    print("PASS 3 x 1426 fee records; charges conserved to integer ticks")

def roof(rows,fee=0):
    # x_i = score/RX overlap, W = exposed GPU wait, lambda_i = slowdown per tick.
    # Other GPU times can overlap RX except before tR and after the final group lands.
    # Therefore W + sum x_i >= R - (N - first_front - dry - final_pre - final_post).
    # min(W + sum lambda_i*x_i) => use cheapest score overlap capacity before more W.
    job=sum(v["free_ticks"] for v in rows)
    misc=sum(v["front_ticks"]+v["pre_ticks"]+v["post_ticks"]+fee for v in rows)
    first=rows[0]["publish_ticks"]+6_000_000
    dry=rows[0]["front_ticks"]+first+rows[-1]["pre_ticks"]+fee+rows[-1]["post_ticks"]
    second=next(v["front_ticks"] for v in rows if v["batch"]==1)
    wait=max(0,first+rows[0]["pages"]*4096-second)
    left=max(0,N*4096-misc+dry-wait)
    cheap=sorted((Fraction(q["busy_ticks"]-q["free_ticks"],q["busy_ticks"]),q["busy_ticks"]+1) for q in rows)
    score=Fraction(0)
    for lam,cap in cheap:
        assert 0<=lam<1
        take=min(cap,left)
        left-=take
        score+=lam*take
    return job+misc+wait+left+int(score)-len(rows)

def limits():
    print("target QPS",2e12*1024/USE,"target us/batch",USE/32e6)
    for kind in ("base","nom","zero","fees"):
        for ns in ((0,) if kind=="base" else (0,50,250)):
            wall=sum(roof(charge(kind,r),ns*3000) for r in (0,1))
            qps=2048*TPS/wall
            bw=2*USE*TPS/wall/1e9
            if kind=="base":assert abs(bw-1991.2742)<.0001
            print(f"{kind} +{ns}ns/group optimistic upper limits {qps:.6f} QPS {bw:.6f} useful GB/s; cycle >= {wall/96e6:.6f} us")

if __name__=="__main__":
    assert __debug__
    reconstruct()
    limits()
