"""Plot selected arms. Check end-to-end metrics against both event logs first."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USEFUL = json.loads((ROOT.parent / "E038_anns-sg3-replay/input/contract.json").read_text())["useful_bytes_per_pass"]
TICKS = 3_000_000  # ticks per microsecond
TARGET_US = USEFUL / 16 / 2e6


def read_csv(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))


def check(arm, table):
    row = table[arm]
    run = ROOT / "results" / row["run"]
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    path = run / "raw" / arm
    wall = wire = wait = contention = nominal = 0
    lat = []
    fees = read_csv(path / "fees.csv")
    for rep in (0, 1):
        d = path / f"r{rep}"
        s = json.loads((d / "stats.json").read_text())
        assert s["cq_retired"] == s["pages"] and s["drained"] and s["pages"] == 11_559_448 and s["peak_qd"] <= 20_000
        g = [{k:int(v) for k,v in r.items()} for r in read_csv(d / "groups.csv")]
        assert len(g) == 32 and s["wall_ticks"] == g[-1]["end"]
        wall += s["wall_ticks"]
        wire += 3*s["wire_any_ps"]
        for i, x in enumerate(g):
            f = fees[32*rep+i]
            assert (int(f["rep"]), int(f["batch"]), int(f["group"])) == (rep,x["batch"],x["group"])
            base = int(f["free_ticks"])
            nominal += base + sum(int(f[k+"_ticks"]) for k in ("front","pre","post"))
            wait += x["wait"]
            contention += x["done"] - x["core"] - base
            if x["group"] == 1:
                lat.append((x["end"] - x["admit"]) / (TICKS*1000))
    assert wall == nominal + wait + contention and len(lat) == 32
    metrics = dict(qps=2048*3e12/wall, useful_GBs=2*USEFUL*3000/wall,
                   any_pct=100*wire/wall, cycle_us=wall/(32*TICKS),
                   mean_ms=sum(lat)/32, p99_ms=max(lat), wait_us=wait/(32*TICKS),
                   contention_us=contention/(32*TICKS))
    for k,v in metrics.items():
        assert math.isclose(float(row[k]),v,rel_tol=1e-5,abs_tol=0.00051), (arm,k,v,row[k])
    label="   路由优先" if arm.startswith("early") else ""
    metrics.update(label=label,nominal_us=nominal/(32*TICKS),route=row["route"],cut=int(row["cut"]))
    return metrics


def plot(items):
    sys.path.append(str(ROOT.parents[1] / "build/tier-frontier/plot-lib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager as fm
    for weight in ("Regular", "Bold"):
        fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.unicode_minus": False})
    navy, muted, teal, gold, sea = "#132E44","#496277","#067C73","#F0BD62","#355D81"
    n=len(items)
    fig=plt.figure(figsize=(12.9,3.65+.63*n),facecolor="white")
    def label(x,y,s,sz=11,c=navy,w="normal",ha="left"):
        fig.text(x,y,s,ha=ha,va="center",color=c,fontsize=sz,weight=w)
    label(.035,.94,"两种路由下，提前切换接收槽能省多少时间？",19,w="bold")
    label(.035,.866,"LAION 30M   /   7 GiB   /   B64、两批在途   /   H200 + HBF 只读模拟   /   相同页面和精排任务",11,muted)
    label(.035,.773,"路由与首组大小",10,muted)
    label(.252,.773,"每批平均完成间隔（µs）",10,muted)
    for pos,txt in ((.770,"QPS"),(.872,"有效 GB/s"),(.963,"供数时间")):
        label(pos,.773,txt,10,muted,ha="right")
    ax=fig.add_axes([.252,.24,.432,.47])
    peak=max(1820,max(x["cycle_us"] for x in items)*1.08)
    ax.set(xlim=(0,peak),ylim=(-.5,n-.5))
    ax.axis("off")
    best=max(x["qps"] for x in items)
    for i,m in enumerate(items):
        y=n-i-1
        fy=.24+.47*(y+.5)/n
        route={"fp32":"FP32","gemm":"GEMM"}[m["route"]]
        label(.035,fy,f"{route}    {m['cut']/262144:.2f} GiB{m['label']}",11,w="bold" if m["qps"]==best else "normal")
        start=0
        for key,color in (("nominal_us",sea),("contention_us",teal),("wait_us",gold)):
            v=m[key]
            ax.barh(y,v,.63,left=start,color=color,linewidth=0)
            if v>130:
                ax.text(start+v/2,y,f"{v:,.0f}",color=navy if key=="wait_us" else "white",
                        ha="center",va="center",fontsize=10,weight="bold")
            start+=v
        ax.text(start+20,y,f"{start:,.0f}",ha="left",va="center",fontsize=10,color=muted,clip_on=False)
        for pos,key,fmt in ((.770,"qps",",.0f"),(.872,"useful_GBs",",.1f"),(.963,"any_pct",".2f")):
            label(pos,fy,format(m[key],fmt)+("%" if key=="any_pct" else ""),12,
                  teal if m["qps"]==best else navy,"bold" if m["qps"]==best else "normal","right")
    for x,t,c in ((.035,"前端、基础精排及控制",sea),(.331,"回传与评分争用",teal),(.579,"GPU 等待数据",gold)):
        label(x,.159,"■",13,c)
        label(x+.022,.159,t,10)
    label(.035,.072,f"各方案平均每批有效载荷相同。达到 2 TB/s 需要把平均完成间隔缩至 {TARGET_US:,.1f} µs。",10,muted)
    fig.savefig(ROOT / "figures/paired.png",dpi=158)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="*", default=[
        "fp32","fp448","fp384","earlyfp384","gemm","gemm448","gemm384",
        "early384","gemm320","early320"])
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    assert __debug__ and len(a.arms)==len(set(a.arms))
    table={x["name"]:x for x in read_csv(ROOT/"analysis/main.csv")}
    data=[check(k,table) for k in a.arms]
    if not a.check_only:
        plot(data)
    print(f"Checked {len(data)} arms, both passes per arm. 2 TB/s target {TARGET_US:.3f} us/batch.")
