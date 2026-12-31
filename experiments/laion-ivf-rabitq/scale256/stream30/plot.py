"""Plot matched-load service, physical waste and response for the 30M stream scan."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[3]/"build/stream30/results"
OUT=HERE.parent/"figure/stream30.png"
INK="#193341"
MUTED="#495f69"
GRID="#d9e4e6"
GPU_COLOR="#94c8c6"
HBF_COLOR="#326579"
WASTE_COLORS=("#216d7b", "#dda947", "#ae7187")
CONFIGS=((480,"monolithic"),(240,"wait"),(240,"early"),(120,"wait"),(120,"early"),(60,"wait"),(60,"early"))
CAUSES=("hint_cold_replaced_per_q","hint_raw_replaced_per_q","hint_raw_longrank_rejected_per_q")


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def inputs():
    best={}
    matched={}
    for c,policy in CONFIGS:
        base=RUN/f"b4.chunk{c}.{policy}"
        row,=read(Path(str(base)+".point.csv"))
        best[c,policy]=row
        pair=[r for r in read(Path(str(base)+".trials.csv")) if int(r["offered_qps"])==600]
        assert len(pair)==2 and {int(r["seed"]) for r in pair}=={12933,84519}
        assert all(r["population"]=="full" and int(r["slots"])==1 for r in pair)
        for r in pair:
            # For this single-slot trace every requested speculative page reached
            # the controller; cause totals can be checked against physical waste.
            assert abs(sum(float(r[k]) for k in CAUSES)-float(r["wasted_pages_per_q"]))<1e-6
        avg={k:mean(float(r[k]) for r in pair) for k in ("mean_ms","completed_qps","tier_GBps","wasted_pages_per_q",*CAUSES)}
        avg["passed"]=sum(r["passed"]=="True" for r in pair)
        matched[c,policy]=avg
    assert all(best[60,p]["passed"]=="False" for p in ("early","wait"))
    return best,matched


def fonts():
    for weight in ("Regular","Bold"):
        font_manager.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":INK,
                         "axes.unicode_minus":False,"axes.axisbelow":True,"font.size":10})


def main():
    best,matched=inputs()
    fonts()
    fig=plt.figure(figsize=(13.2,8.35),facecolor="white")
    fig.text(.050,.959,"LAION 30M 分块预取的服务时间与废读",fontsize=23,weight="bold",va="top")
    fig.text(.051,.888,"真实 GPU 阶段计时与 HBF 模拟回放   /   batch 4，单个在途微批   /   480 个倒排列表   /   7 GiB 显存   /   固定最终 256 个候选",
             fontsize=11,color=MUTED)
    fig.text(.052,.818,"单个微批的服务时间",fontsize=15,weight="bold")
    fig.text(.572,.818,"600 到达 QPS 下每查询的无效预取页",fontsize=15,weight="bold")
    a=fig.add_axes([.132,.450,.37,.294])
    pos=(6.8,5.5,4.5,3.4,2.4,1.3,.3)
    names=("原始整扫","2 波   等齐","预取","4 波   等齐","预取","8 波   等齐","预取")
    a.grid(axis="x",color=GRID,lw=.8)
    for y,key in zip(pos,CONFIGS):
        g=float(best[key]["gpu_sw_ms"])
        h=float(best[key]["hbf_exposed_ms"])
        a.barh(y,g,.60,color=GPU_COLOR)
        a.barh(y,h,.60,left=g,color=HBF_COLOR)
        a.text(g-.10,y,f"{g:.2f} ms",va="center",ha="right",fontsize=9)
        a.text(g+h+.10,y,f"{1000*h:.0f} µs",va="center",fontsize=9,color=HBF_COLOR)
    a.set_yticks(pos,names)
    a.set_ylim(-.4,7.45)
    a.set_xlim(0,7.7)
    a.set_xticks([0,2,4,6])
    a.set_xlabel("时间（ms / 批）")
    a.tick_params(length=0)
    a.spines[["top","left","right"]].set_visible(False)
    a.spines["bottom"].set_color(GRID)
    fig.legend((Patch(color=GPU_COLOR),Patch(color=HBF_COLOR)),("GPU 与软件执行","阻塞在关键路径上的 HBF 等待"),
               loc="upper left",bbox_to_anchor=(.048,.798),ncol=2,frameon=False,fontsize=9,columnspacing=1.4)
    fig.legend(tuple(Patch(color=x) for x in WASTE_COLORS),("长码页·被替换","原始页·短码替换","原始页·精化淘汰"),
               loc="upper left",bbox_to_anchor=(.568,.798),ncol=3,frameon=False,fontsize=8.8,
               handlelength=1.3,columnspacing=1.0,handletextpad=.4)
    a=fig.add_axes([.606,.450,.332,.294])
    a.grid(axis="y",color=GRID,lw=.8)
    for x,c in enumerate((240,120,60)):
        r=matched[c,"early"]
        bottom=0.
        for color,key in zip(WASTE_COLORS,CAUSES):
            val=r[key]
            a.bar(x,val,.58,bottom=bottom,color=color,zorder=3)
            if val>=12:
                a.text(x,bottom+val/2,f"{val:.1f}",ha="center",va="center",
                       color="white" if color!=WASTE_COLORS[1] else INK,fontsize=9)
            else:
                a.annotate(f"{val:.1f}",(x+.28,bottom+val/2),(x+.41,bottom+val/2+7),
                           ha="left",va="center",fontsize=8.7,color="#886114",
                           arrowprops={"arrowstyle":"-","lw":.75,"color":"#a57828"})
            bottom+=val
        a.text(x,bottom+6,f"{bottom:.1f}",ha="center",va="bottom",fontsize=11,weight="bold")
    a.set_xticks((0,1,2),("2 波","4 波","8 波"))
    a.set_ylabel("4 KiB 页 / 查询")
    a.set_ylim(0,325)
    a.set_xlim(-.55,2.65)
    a.spines[["top","right","left"]].set_visible(False)
    a.spines["bottom"].set_color(GRID)
    a.tick_params(length=0)
    fig.text(.052,.334,"同一到达负载下的端到端结果",fontsize=15,weight="bold")
    fig.text(.315,.336,"600 查询 / 秒，数值按“等齐后读取 ／ 边扫边预取”排列。",fontsize=10,color=MUTED)
    def pair(c,k,fmt):
        if c==480:
            return format(matched[c,"monolithic"][k],fmt)
        return "  /  ".join(format(matched[c,p][k],fmt) for p in ("wait","early"))
    labels=("扫描方式","完成 QPS","平均延迟（ms）","返回带宽（GB/s）","10 ms 达标种子数（共 2）")
    rows=[]
    for c,name in ((480,"原始整扫"),(240,"2 波 × 240 列表"),(120,"4 波 × 120 列表"),(60,"8 波 × 60 列表")):
        rows.append([name,pair(c,"completed_qps",".1f"),pair(c,"mean_ms",".2f"),
                     pair(c,"tier_GBps",".2f"),pair(c,"passed","d")])
    t=fig.add_axes([.053,.104,.892,.197])
    t.set_axis_off()
    table=t.table(cellText=rows,colLabels=labels,bbox=(0,0,1,1),cellLoc="left",colLoc="left",
                  colWidths=(.20,.175,.18,.2,.245))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (i,j),cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#e5eeef" if i==0 else ("#f4f7f7" if i%2 else "white"))
        if i==0:cell.get_text().set_weight("bold")
    fig.text(.053,.058,"单批服务时间不含凑批和排队。废读按最终需求页去重，原始页的淘汰原因由最后短码 512 和精化 256 两道边界归属。",fontsize=9,color=MUTED)
    fig.text(.053,.029,"平均延迟含凑批与排队。每条轨迹的整体均值及后半段均值均须 ≤ 10 ms。8 波在本轮扫过的到达率中均未通过双种子复核。",fontsize=9,color=MUTED)
    fig.savefig(OUT,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
