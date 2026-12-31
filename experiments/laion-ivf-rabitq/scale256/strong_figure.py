"""Assemble independent SLO confirmations and live equal-traffic checks."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, LogLocator

FIG = Path(__file__).resolve().parent / "figure"
REF = Path("build/strongrefs")
DRAM = Path("build/strongdram")
NVME = Path("build/strongnvme")
EVIDENCE = Path("build/laion-ivf/strict256")
MODES = ("vram-exact", "dram", "nvme", "hbf-256", "hbf-feedback-all")
LABELS = ("全显存", "GPU + DRAM", "GPU + NVMe", "HBF 固定 256", "HBF 按页反馈")
BYTES = 256 * 1024
SIZES = (1, 10, 30)

def read(path):
    return json.loads(path.read_text())

def avg(runs, field):
    return mean(t[field] for t in runs)

def row(n, mode):
    base = dict(size_m=n, system=mode)
    if mode=="vram-exact" and n>1:
        return dict(**base, status="VRAM capacity")
    if mode=="dram" and n==30:
        return dict(**base, status="DRAM capacity")
    if mode=="dram":
        record=read(DRAM/f"{n}m.summary.json")
        point=record["best"]
        method=point["method"]
        accuracy=read(DRAM/f"{n}m.{method}.{point['b']}.json")["recall"]
        light=record["matched80"]["trials"]
        matched_bw=record["matched80"]["achieved_MBps"]
        peak=record["peak"]
    elif mode=="nvme":
        contenders={device:read(directory/f"{n}m.load.json") for device,directory in
                    (("GPU",NVME),("CPU",NVME/"cpu"),("overlap",Path("build/strongpipe")))}
        def operating_point(device):
            item=contenders[device]
            matched=item.get("matched80",{}).get("trials",[])
            latency=avg(matched,"lat_ms") if matched else float("inf")
            return (item["best"] or {"rate":0})["rate"], -latency
        chosen=max(contenders,key=operating_point)
        record=contenders[chosen]
        point=record["best"]
        method=("ZHITAI rolling AIO + concurrent CPU exact" if chosen=="overlap" else f"ZHITAI rolling AIO + {chosen} exact")
        if chosen=="overlap" and point:base["inflight_queries"]=point["workers"]
        for device,test in contenders.items():
            if test["best"]:
                base[f"nvme_{device.lower()}_rerank_qps"]=avg(test["best"]["trials"],"completed_qps")
        accuracy=record["recall"]
        light=record["matched80"]["trials"]
        matched_bw=avg(light,"tier_MBps")
        peak=record["peak"]
    else:
        record=read(REF/f"{n}m.{mode}.json")
        point=record["best"]
        method=mode
        accuracy=record["recall"]
        light=record["matched"]
        matched_bw=avg(light,"path_gbs")*1000 if light else None
        peak=record["peak_gib"]
    assert accuracy>=.95 and peak<=7
    base.update(implementation=method,recall=accuracy,peak_gib=peak,
                live_80_MBps=matched_bw,live_80_ms=avg(light,"lat_ms") if light else None)
    if not point:
        return dict(**base,status="no passing load",observed_completed_qps=avg(light,"completed_qps"),
                    observed_mean_ms=avg(light,"lat_ms"),observed_tier_GBps=matched_bw/1000,
                    observation="live 80 MB/s diagnostic")
    trials=point["trials"]
    assert point["passed"] and len(trials)==2 and max(t["lat_ms"] for t in trials)<=10
    qps=avg(trials,"completed_qps")
    useful=qps*BYTES/1e9
    external=0.
    if mode=="dram":
        external=useful
    elif mode=="nvme":
        external=avg(trials,"tier_MBps")/1000
    elif mode.startswith("hbf"):
        external=avg(trials,"path_gbs")
    batch=point.get("b",record.get("batch"))
    if mode=="nvme" and "active_GBps" in trials[0]:
        base["page_read_active_GBps"]=avg(trials,"active_GBps")
        base["active_bandwidth_source"]="native direct reader"
    if mode.startswith("hbf"):
        service=read(EVIDENCE/f"{n}m.{mode}.{batch}.json")
        base["page_read_active_GBps"]=batch*(service["pages"]+service["code_pages"])*4096/(service["media_ms"]*1e6)
        base["active_bandwidth_source"]="simulated same-batch media-only sweep"
    return dict(**base,status="qualified",completed_qps=qps,mean_ms=avg(trials,"lat_ms"),
                batch=batch,offered_qps=point["rate"],tier_GBps=external,raw_useful_GBps=useful,
                worst_seed_mean_ms=max(t["lat_ms"] for t in trials))

def dot(ax,x,y,label,color,hollow):
    ax.scatter(x,y,s=30,facecolor="white" if hollow else color,edgecolor=color,lw=1.8,zorder=3)
    # Place the label in the longer half of the logarithmic plotting area.
    left=x>(ax.get_xlim()[0]*ax.get_xlim()[1])**.5
    ax.annotate(label,(x,y),xytext=(-7 if left else 7,0),textcoords="offset points",
                ha="right" if left else "left",va="center",fontsize=9,color="#233c4b")

def draw(rows):
    for weight in ("Regular","Bold"):
        font_manager.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(14.4,8.3),sharey=True)
    fig.subplots_adjust(left=.15,right=.98,bottom=.13,top=.795,wspace=.19)
    fig.text(.032,.934,"单 GPU 检索 LAION 时，HBF 在什么规模上有优势？",size=21,weight="bold",color="#193744")
    fig.text(.033,.885,"显存预算 7 GiB    ·    Recall@10 ≥ 95%    ·    平均端到端延迟 ≤ 10 ms    ·    IVF–RaBitQ 选出 256 个候选，全部精排",size=11,color="#486573")
    qmin=min(r["completed_qps"] for r in rows if r["status"]=="qualified")
    configs=[((min(35,qmin*.7),120000),"达标吞吐","完成 QPS  ·  平均延迟 ms"),((.035,18),"达标点的带宽","二级读取 / 有效精排载荷（GB/s）"),
             ((.14,60),"固定二级读流量对照","平均延迟 ms  ·  实际读流量 MB/s")]
    for ax,(bounds,title,xlabel) in zip(axes,configs):
        ax.set_xscale("log");ax.set_xlim(bounds);ax.set_ylim(17.7,-.7);ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce5e6",lw=.8);ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=12)
        ax.set_xlabel(xlabel,fontsize=10,labelpad=8);ax.tick_params(axis="both",which="both",length=0,labelsize=9)
        ax.xaxis.set_major_locator(LogLocator(base=10,numticks=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v/1000:g}k" if v>=1000 else f"{v:g}"))
        for s in ax.spines.values():s.set_visible(False)
    axes[2].axvline(10,color="#bd7342",ls="--",lw=1)
    ticks=[];labs=[]
    for i,n in enumerate(SIZES):
        baseline=next(r for r in rows if r["size_m"]==n and r["system"]=="hbf-256")
        head=i*6
        for ax in axes:ax.axhspan(head-.36,head+.36,color="#edf3f4",lw=0)
        axes[0].text(.02,head,f"{n}M    ·    Recall@10 {baseline['recall']:.2%}",transform=axes[0].get_yaxis_transform(),va="center",weight="bold",fontsize=9)
        for m,(mode,label) in enumerate(zip(MODES,LABELS),1):
            y=head+m;ticks.append(y);labs.append(label)
            r=next(r for r in rows if r["size_m"]==n and r["system"]==mode)
            hollow=mode.startswith("hbf")
            if r["status"]!="qualified":
                reason={"DRAM capacity":"主存容量不足","VRAM capacity":"显存容量不足","no passing load":"测试负载未达标"}[r["status"]]
                if "observed_completed_qps" in r:
                    reason=f"{r['observed_completed_qps']:.1f} QPS · {r['observed_mean_ms']:.2f} ms（超标）"
                    observed=r['observed_tier_GBps']
                    useful=r['observed_completed_qps']*BYTES/1e9
                    axes[1].text(.025,y,f"{observed:.3f} / {useful:.3f}（超标点）",transform=axes[1].get_yaxis_transform(),va="center",color="#96592c",fontsize=9)
                axes[0].text(.025,y,reason,transform=axes[0].get_yaxis_transform(),va="center",color="#73838c",fontsize=9)
            else:
                dot(axes[0],r["completed_qps"],y,f"{r['completed_qps']:,.0f} · {r['mean_ms']:.2f}","#304d73",hollow)
                if r["tier_GBps"]>0:
                    dot(axes[1],r["tier_GBps"],y,f"{r['tier_GBps']:.2f} / {r['raw_useful_GBps']:.2f}","#217b75",hollow)
                else:
                    axes[1].text(.025,y,f"0 / {r['raw_useful_GBps']:.2f}（显存精排）",transform=axes[1].get_yaxis_transform(),va="center",fontsize=9)
            if r.get("live_80_ms") is not None:
                dot(axes[2],r["live_80_ms"],y,f"{r['live_80_ms']:.2f} · {r['live_80_MBps']:.1f}","#ad6933",hollow)
            elif mode=="vram-exact" and r["status"]=="qualified":
                axes[2].text(.025,y,"无二级访问",transform=axes[2].get_yaxis_transform(),va="center",fontsize=9,color="#73838c")
    axes[0].set_yticks(ticks,labs)
    fig.text(.032,.064,"实心点为本机实测，空心点为实测 GPU 加 HBF 简化模型（2 通道、共 32 个 bank、2.72 µs 冷读）。中、右图的二级带宽按后端读请求载荷计量。全显存行给出逻辑精排载荷。",fontsize=9,color="#425965")
    fig.text(.032,.031,"右图为实际执行检索的 batch 1 开放负载，目标 80 MB/s，标注两条轨迹的平均流量。HBF 使用模拟时钟。所有方案共享同一规模的候选。",fontsize=9,color="#425965")
    for ext in ("png","pdf"): fig.savefig(FIG/f"strong_scale.{ext}",dpi=175)
    plt.close(fig)

if __name__=="__main__":
    data=[row(n,m) for n in SIZES for m in MODES]
    for n in SIZES:
        assert len({r["recall"] for r in data if r["size_m"]==n and "recall" in r})==1
    for n in SIZES:
        results={k:read(REF/f"{n}m.{k}.json") for k in MODES[-2:]}
        sweeps = [{s["b"]:s["times"] for s in results[k]["screen"]} for k in MODES[-2:]]
        common = set(sweeps[0]) & set(sweeps[1])
        batch=min(common,key=lambda b:abs(b-results["hbf-256"]["batch"]))
        service=[mean(v[batch]) for v in sweeps]
        comparison="same batch, separate runs"
        check=results["hbf-feedback-all"].get("small_batch_check")
        paired=read(Path(check)).get("paired_b4") if check else None
        if paired:
            batch=paired["b"]
            service=[mean(paired[k]["times"]) for k in MODES[-2:]]
            comparison=f"alternating order on {len(paired['start_rows'])} common batches"
        for r in data:
            if r["size_m"]==n and r["system"] in MODES[-2:]:
                r["same_batch"]=batch
                r["same_batch_mean_service_ms"]=service[MODES[-2:].index(r["system"])]
                r["service_comparison"]=comparison
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (FIG/"strong_scale.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(data)
    draw(data)
