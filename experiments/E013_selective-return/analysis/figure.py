from pathlib import Path
import sys,csv
import numpy as np
sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm,pyplot as plt
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":10.5})
d=Path(__file__).resolve().parents[1]
def table(folder):
    return {(r["arm"],int(r["qd"])):r for r in csv.DictReader((folder/"service.csv").open()) if r["mode"]=="direct"}
primary=table(d/"analysis")
confirm=table(d/"analysis/confirm-001")
names=["full","single","mask0","mask10","mask20"]
labels=["对齐全副本","整页单副本","按需单副本","按需 + 10%","按需 + 20%"]
colors=["#2c425e","#8ba0b6","#007c70","#519792","#519792"]
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,4.35),gridspec_kw={"width_ratios":[.96,1.5]})
for a in [ax,bx]:
    a.spines[["top","right"]].set_visible(False)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=5)
    a.grid(axis="x",color="#e7ebef")
y=np.arange(5)[::-1]
wire=[float(primary[key,20000]["return_mb_q"]) for key in names]
ax.barh(y,wire,height=.52,color=colors)
for j,v in enumerate(wire):
    ax.text(v+1.3,y[j],f"{v:.2f}",va="center",fontsize=9.5)
ax.set_xlim(0,86);ax.set_yticks(y,labels)
ax.set_title("每查询实际计费的返回量（MB）",loc="left",pad=13,fontsize=12)
ax.set_xticks([0,20,40,60,80])
bx.set_yticks(y,labels)
bx.set_title("相对同轮全副本的吞吐保留率",loc="left",pad=13,fontsize=12)
bx.axvline(100,color="#32435f",lw=1.15,ls="--")
for idx,(ds,depth,offset,col,marker,label) in enumerate([(primary,512,-.19,"#90a5bc","o","QD 512"),(primary,20000,0,"#007c70","s","QD 20,000"),(confirm,20000,.19,"#bc6b32","D","QD 20,000 复测")]):
    a=np.array([[float(ds[key,depth][k])*100 for k in ["retention","retention_lo","retention_hi"]] for key in names])
    bx.errorbar(a[:,0],y+offset,xerr=[a[:,0]-a[:,1],a[:,2]-a[:,0]],fmt=marker,ms=4.6,elinewidth=1.5,capsize=2.5,color=col,label=label)
bx.set_xlim(72,109)
bx.set_xticks([75,80,85,90,95,100,105],["75%","80%","85%","90%","95%","100%","105%"])
bx.legend(loc="upper center",bbox_to_anchor=(.5,-.115),ncols=3,frameon=False,fontsize=9)
fig.subplots_adjust(left=.127,right=.98,top=.76,bottom=.24,wspace=.36)
fig.text(.03,.91,"相同的 Top-10 结果，少回传约 48% 的单副本数据",fontsize=15,color="#173651")
fig.text(.03,.035,"LAION 30M   /   每批 4 条   /   GPU 实测 + 模拟 HBF   /   假设每页感测一次，按 1 KiB 返回有效行。误差线为配对 95% 区间。",fontsize=9.7,color="#354e62")
fig.savefig(d/"figures/selective.png",dpi=155,bbox_inches="tight")
