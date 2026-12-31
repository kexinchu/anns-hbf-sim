"""Publication figure using E011 primary and auxiliary budget sweeps."""
from pathlib import Path
import sys,csv
import numpy as np
sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
d=Path(__file__).resolve().parents[1]
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":11,"axes.unicode_minus":False})
rows=[r for r in csv.DictReader((d/"analysis/service.csv").open()) if r["mode"]=="direct"]
ports=list(csv.DictReader((d/"analysis/receiver.csv").open()))
labels=["全副本","单副本","复制 5%","复制 10%","复制 20%"]
colors=["#243f60","#087f77","#9ec4c5","#659da6","#30758e"]
def vals(qd,key):
    return np.array([float(r[key]) for r in rows if int(r["qd"])==qd])
fig,axs=plt.subplots(1,3,figsize=(13.6,4.8),gridspec_kw={"width_ratios":[1.07,1.05,1.1]})
for ax in axs:
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="x",color="#e7ebef")
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
ax,bx,cx=axs
y=np.arange(5)[::-1]
cap=vals(20000,"capacity_gib")
ax.barh(y,cap,height=.55,color=colors)
for j,x in enumerate(cap):
    ax.text(x+1.35,y[j],f"{x:.2f}",va="center",fontsize=10)
ax.set_xlim(0,98);ax.set_xticks([0,25,50,75])
ax.set_yticks(y,labels)
ax.set_title("HBF 向量区容量（GiB）",loc="left",pad=14,fontsize=13)
for i,(v,marker,color,label) in enumerate([(512,"o","#95a5b5","QD 512"),(20000,"s","#087f77","QD 4,096 / 20,000")]):
    x=vals(v,"qps")
    yy=y+(-.13 if i==0 else .13)
    bx.hlines(yy,0,x,color=color,lw=2.4)
    bx.scatter(x,yy,s=32,marker=marker,color=color,label=label,zorder=3)
    for j,val in enumerate(x):bx.text(val+55,yy[j],f"{val:,.0f}",va="center",fontsize=9.4,color="#33475c")
bx.set_yticks(y,labels)
bx.set_xlim(0,2040)
bx.set_xticks([0,500,1000,1500])
bx.set_title("整页返回吞吐（QPS）",loc="left",pad=14,fontsize=13)
bx.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncols=2,fontsize=9,frameon=False)
for arm,label,col in [("single","单副本","#087f77"),("copy20","复制 20%","#355782")]:
    data=[r for r in ports if r["arm"]==arm]
    x=[float(r["receive_gbs"]) for r in data]
    v=[100*float(r["retention"]) for r in data]
    cx.plot(x,v,"o-",color=col,lw=2,ms=4,label=label)
cx.set_xscale("log",base=2)
cx.set_xticks([250,512,1024,2048,3072],["250","512","1,024","2,048","3,072"])
cx.tick_params(axis="x",labelsize=9)
cx.set_xlim(220,3400);cx.set_ylim(81,100)
cx.set_yticks([85,90,95,100],["85%","90%","95%","100%"])
cx.axhline(90,color="#c06f36",ls="--",lw=1.3)
cx.scatter([512],[90.06],s=44,color="#c06f36",zorder=5)
cx.annotate("512 GB/s 时为 90.06%",xy=(512,90.06),xytext=(465,84.1),
            color="#9c4b1c",fontsize=9.5,arrowprops={"arrowstyle":"->","color":"#c06f36"})
cx.set_title("相对全副本的吞吐保留率",loc="left",pad=14,fontsize=13)
cx.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncols=2,fontsize=9,frameon=False)
cx.set_xlabel("假设接收写入能力（GB/s）",fontsize=9.5)
cx.xaxis.set_label_coords(.5,-.27)
fig.subplots_adjust(left=.079,right=.976,wspace=.40,bottom=.285,top=.776)
fig.text(.022,.931,"LAION 30M    |    计入 GPU 提交、通知和数据落位后的容量与吞吐",fontsize=16,color="#142e4b")
fig.text(.023,.031,"Recall@10 95.068%    ·    每批 4 条，单批在途    ·    GPU 分段实测 + HBF 时序模拟    ·    右图固定 QD 20,000，单独改变接收端带宽",fontsize=10,color="#384e63")
fig.savefig(d/"figures/delivery.png",dpi=145,bbox_inches="tight")
