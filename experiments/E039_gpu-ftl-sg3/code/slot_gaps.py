"""F409. Account for the no-transfer intervals in the existing two-pass SG3 trace."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MOT = HERE.parent / "E046_motivation-sg3"
PATHS = HERE.parent / "E049_original-serial/analysis/spann_paths.csv"
TICKS_US = 3_000_000


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def read_pass(rep):
    p = HERE / f"results/pipeline-001/raw/w2s2-r{rep}"
    q = MOT / f"results/wire64-001/raw/r{rep}"
    assert (p / "groups.csv").read_bytes() == (q / "groups.csv").read_bytes()
    stats = json.loads((q / "stats.json").read_text())
    wire = stats.pop("wire_any_ps") * 3
    assert stats == json.loads((p / "stats.json").read_text()) and stats["drained"]
    g = [{k: int(v) for k, v in row.items()} for row in rows(p / "groups.csv")]
    assert [(r["batch"], r["group"]) for r in g] == [(i//2, i%2) for i in range(32)]
    assert stats["pages"] == sum(r["pages"] for r in g) == 11_559_448
    assert g[0]["admit"] == 0 and g[-1]["end"] == stats["wall_ticks"]
    parts = dict(wire=wire, slot=0, issue=0, startup=g[0]["first"],
                 drain=g[-1]["end"] - g[-1]["ready"], within=-wire)
    for i in range(0, len(g), 2):
        a, b = g[i:i+2]
        # Two overlapping issue-to-last-ACK windows, hence a single interval.
        assert a["first"] < b["first"] < a["ready"] <= a["start"] <= a["core"]
        assert a["core"] < b["ready"] < a["done"] == a["end"] <= b["start"]
        parts["within"] += b["ready"] - a["first"]
        if i + 2 < len(g):
            nxt = g[i+2]
            assert nxt["publish"] < b["ready"] < a["end"] < nxt["first"]
            assert a["slots"] == 2 and a["live"] == 0
            parts["slot"] += a["end"] - b["ready"]
            parts["issue"] += nxt["first"] - a["end"]
    assert min(parts.values()) >= 0 and sum(parts.values()) == stats["wall_ticks"]
    return parts, g


def paths():
    out = {}
    for row in rows(PATHS):
        kind = row["path"]
        key = (kind, int(row["B"]), int(row["W"]), row["active_slots"])
        qps, duty, useful, wire = (float(row[k]) for k in ("qps","any_pct","useful_GBs","wire_GBs"))
        wall = 1024e3 / qps
        assert math.isclose(float(row["pages_q"])*4096*qps/1e9, wire, rel_tol=2e-5)
        out[key] = (wall, wall*duty/100, duty, qps, useful*1e3/qps, wire*100/duty, useful/wire)
    assert len(out) == 7
    return out


def plot(samples, stats, groups):
    sys.path.append(str(HERE.parents[1] / "build/tier-frontier/plot-lib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager as fm
    for weight in ("Regular", "Bold"):
        fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.unicode_minus": False})
    dark, detail, teal, gray, gold, blue = "#122E45","#486177","#007E75","#DDE7EE","#FFDE9E","#3169A2"
    fig = plt.figure(figsize=(12.2,7.3),facecolor="white")
    def caption(x,y,s,sz=11,color=dark,weight="normal",ha="left"):
        fig.text(x,y,s,ha=ha,va="center",color=color,fontsize=sz,weight=weight)
    caption(.035,.948,"SPANN 的 HBF 供数时间为什么会上升？",20,weight="bold")
    caption(.035,.899,"LAION 30M   /   1,024 条查询   /   7 GiB   /   H200 + SG3 只读模拟   /   供数按至少一个通道回传计",11,detail)
    ax = fig.add_axes([.248,.493,.532,.328])
    ax.set_xlim(0,42)
    ax.set_ylim(-.62,4.94)
    ax.axis("off")
    def label(x,y,s,c=dark,ha="center",w="normal",size=11):
        ax.text(x,y,s,ha=ha,va="center",color=c,weight=w,fontsize=size,clip_on=False)
    caption(.035,.841,"方案与批宽 / 在途批数",10,detail)
    caption(.248,.841,"回传时间（ms）",10,teal,"bold")
    caption(.408,.841,"无回传时间（ms）",10,detail,"bold")
    label(47.2,5.28,"供数占比",detail,"right",size=10)
    label(55.4,5.28,"QPS",detail,"right",size=10)
    labels = ["原始  160/1","原始  80/2","主辅列表 · 单槽  64/1","主辅列表 · 双槽  64/1","主辅列表 · 双槽  64/2"]
    seq = [("E047",160,1,"one per batch"),("E047",80,2,"one per batch"),
           ("E039",64,1,"1"),("E039",64,1,"2"),("E039",64,2,"2")]
    for i,(key,name) in enumerate(zip(seq,labels)):
        wall,on,duty,qps,*_ = samples[key]
        y=4.40-i-(.34 if i>=2 else 0)
        label(-16.8,y,name,dark,"left")
        ax.barh(y,on,.72,color=teal)
        ax.barh(y,wall-on,.72,left=on,color=gray)
        label(on/2,y,f"{on:.2f}","white",w="bold")
        label((on+wall)/2,y,f"{wall-on:.2f}")
        label(47.2,y,f"{duty:.2f}%",teal,"right","bold")
        label(55.4,y,f"{qps:,.0f}",dark,"right","bold")
    ax.plot([-16.8,55.4],[2.73,2.73],lw=.8,color=gray,clip_on=False)
    pct=100*stats["slot"]/(sum(stats.values())-stats["wire"])
    caption(.035,.450,f"双槽、两批在途时，{pct:.1f}% 的无回传时间花在等接收槽释放",16,weight="bold")
    caption(.035,.402,"下图取第一遍第 3 批。计时从本批首次发页开始，取页区间包含感测、回传及落位。",10,detail)
    a,b,n=groups[4:7]
    # One real inter-batch boundary. X positions use the same elapsed clock.
    ax=fig.add_axes([.155,.139,.789,.221])
    base=a["first"]
    def t(x):
        return (x-base)/TICKS_US/1000
    ax.set_xlim(0,2.08)
    ax.set_ylim(-.66,2.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",length=0,pad=7,colors=detail)
    ax.set_xticks([0,.4,.8,1.2,1.6,2.0],["0","0.4","0.8","1.2","1.6","2.0 ms"])
    ax.set_yticks([2,1,0],["槽 A","槽 B","下一批"])
    ax.axvspan(t(b["ready"]),t(a["end"]),color=gold,alpha=.63,lw=0)
    def band(y,start,end,color,s,fg="white"):
        x0,x1=t(start),t(end)
        ax.barh(y,x1-x0,.68,left=x0,color=color)
        ax.text((x0+x1)/2,y,s,ha="center",va="center",color=fg,fontsize=10,weight="bold")
    band(2,a["first"],a["ready"],teal,"第 1 组取页")
    band(2,a["start"],a["end"],blue,"第 1 组精排")
    band(1,b["first"],b["ready"],teal,"第 2 组取页")
    band(1,b["ready"],b["start"],gold,"已到齐，等精排",dark)
    band(1,b["start"],b["end"],blue,"精排")
    band(0,n["front"],n["publish"],gray,"路由及准备",dark)
    band(0,n["publish"],n["first"],"#F2F5F8","请求已就绪，等槽 A",detail)
    band(0,n["first"],base+int(2.08e3*TICKS_US),teal,"开始取页")
    caption(.035,.042,f"橙色区间内，上一轮读请求已全部完成，两个槽仍被占用。本例持续 {(t(a['end'])-t(b['ready']))*1000:.0f} µs，30 个批间边界平均 {stats['slot']/TICKS_US/30:.0f} µs。",10,detail)
    fig.savefig(HERE/"figures/slot-gaps.png",dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    data = paths()
    (a, g), (b, _) = map(read_pass, (0, 1))
    total = {k:a[k]+b[k] for k in a}
    w = sum(total.values())
    wall, on = data["E039",64,2,"2"][:2]
    assert math.isclose(w/(2e3*TICKS_US),wall)
    assert math.isclose(total["wire"]/(2e3*TICKS_US),on)
    print("category,us_per_batch,pct_wall,pct_no_return")
    for k,v in total.items():
        off = "" if k=="wire" else f"{100*v/(w-total['wire']):.6f}"
        print(f"{k},{v/(32*TICKS_US):.6f},{100*v/w:.6f},{off}")
    if args.plot:
        plot(data,total,g)


if __name__ == "__main__":
    main()
