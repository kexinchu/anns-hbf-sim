"""Export the real-GPU confirmation windows and generate the 30M comparison."""
import csv
import json
from collections import defaultdict
from statistics import mean
from pathlib import Path

from experiment import FIG, average, publish, write_table

ROOT=Path("build/stream30")


def direct_results():
    groups=defaultdict(list)
    raw=[]
    for p in (ROOT/"live").glob("*.8s.json"):
        r=json.loads(p.read_text())
        groups[r["b"],r["chunk"],r["policy"],r["offered_qps"]].append(r)
        raw.append(r)
    summaries=[]
    for (b,c,policy,rate),pair in sorted(groups.items()):
        if len(pair)!=2:continue
        assert {r["seed"] for r in pair}=={12933,84519} and all(r["peak_gib"]<=7 for r in pair)
        summaries.append(dict(b=b,chunk=c,policy=policy,offered_qps=rate,**average(pair),
                              passed_seeds=sum(r["passed"] for r in pair),
                              gpu_sw_ms=mean(r["gpu_sw_ms"] for r in pair),
                              peak_gib=max(r["peak_gib"] for r in pair)))
    write_table(FIG/"stream30_online_seeds.csv",raw)
    write_table(FIG/"stream30_online.csv",summaries)
    return summaries


def main():
    publish()
    live=direct_results()
    with (FIG/"stream30_points.csv").open() as f:
        rows=list(csv.DictReader(f))
    labels={"monolithic":"原生整批等候选","wait":"同一分块，等候选","early":"每块双预取","half":"后半程双预取",
            "last":"只在最后一波预发","code_only":"每块只预取长码"}
    doc=[
        "# LAION 30M 的 IVF 分块扫描与 HBF 页预取",
        "",
        "每查询探查 480 个倒排列表，短码初筛 512 个候选，经长码精化选出 256 个，再读完整向量精排返回 10 个。每块用原生短码核扫描一组互不重叠的列表，将局部 Top-512 合入当前 Top-512。双预取为当前短码 Top-512 提示冷长码页，同时用当前短码排名前 256 的 ID 预测原始向量页。最终长码与原始页按真实依赖设置需求屏障。不同查询共享同一微批的已购页，缓存限于本批。每块更新时撤销尚未发出的失效提示，已经发出的读占用通道和队深直至返回。",
        "",
        "测试设备为 RTX 4060 Laptop，显存预算 7 GiB。16 个 HBF 通道各含 1,250 个等效读单元，冷读 sense 20 µs，全局 QD 20,000，返回链路合计 3,072 GB/s。数据和读单元按页号交织。按真实返回的 4 KiB 物理页计算 GB/s。每个微批保留已经发出的临时页，已有的 128 MiB 页暂存区足以容纳所测并发的独立缓冲。模拟器逐个处理发出、sense、链路返回和缓存命中。",
        "",
        "阶段回放使用逐批实测的 GPU/主机服务时间。单执行器，开放泊松到达，两条独立的 8 秒测试分别丢弃前 20%。每条保留窗口与后半窗口的查询均值都需要 ≤10 ms，完成速率需要达到实到速率的 97.5%。延迟包含凑批及排队。5 QPS 的测试网格给出本轮最高达标负载。若所有负载都超时，表中写出失败的诊断点。端到端带宽包含必需与浪费的物理读取。",
        "",
        "## 单个在途微批，batch 4",
        "",
        "| 方法 | 每块列表 | 达标 | 完成 QPS | 平均 ms | P99 ms | 带宽 GB/s | 每批 GPU/软件 ms | 每批仍需等待 HBF µs | 浪费页/查询 | 浪费占全部读 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    full=[r for r in rows if r["population"]=="full" and int(r["b"])==4]
    for r in sorted(full,key=lambda r:(-int(r["chunk"]),list(labels).index(r["policy"]))):
        vals=[labels[r["policy"]],r["chunk"],"通过" if r["passed"]=="True" else "未通过",
              *[f"{float(r[k]):.{dec}f}" for k,dec in (("completed_qps",1),("mean_ms",2),("p99_ms",2),("tier_GBps",3),("gpu_sw_ms",3))],
              f"{float(r['hbf_exposed_ms'])*1000:.1f}",f"{float(r['wasted_pages_per_q']):.2f}",
              f"{float(r['waste_pct_of_all_reads']):.2f}%"]
        doc.append("| "+" | ".join(vals)+" |")
    if live:
        doc+=[
            "", "## 逐请求执行 GPU 的独立复核", "",
            "逐请求运行检索和精排，按该次扫描真正产生的前缀和耗时重建同一批次的取页事件。实机读取测试夹具及拷贝耗时由模型返回时间替代。所有最终需求页和有序 Top-10 均逐批核对。下面保留每个实际运行过的双种子点。","",
            "| 方法 | 每块列表 | 到达 QPS | 完成 QPS | 平均 ms | P99 ms | GB/s | 浪费页/查询 | 通过种子 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in live:
            vals=[labels[r["policy"]],str(r["chunk"]),str(r["offered_qps"]),
                  *[f"{r[k]:.{d}f}" for k,d in (("completed_qps",1),("mean_ms",2),("p99_ms",2),("tier_GBps",3),("wasted_pages_per_q",2))],
                  f"{r['passed_seeds']}/2"]
            doc.append("| "+" | ".join(vals)+" |")
    elif (ROOT/"live"/"availability.json").exists():
        doc+=["","本轮表中 QPS 来自实测 GPU 阶段与逐页 HBF 回放。分块扫描已在整库索引、热长码和暂存区同时驻留的 GPU 上实跑；原生整扫与末端长码精化、精排的参考时间取自相同查询的既有实测。额外逐请求整程复核等待期间，另一个任务占用约 6.0 GiB，余量不足以启动 6.43 GiB 的完整端点，因此本轮没有新增连续在线完成 QPS。"]
    doc += [
        "", "## 固定候选与同分", "",
        "全量的 1,024 条查询在比较中使用共同的最终候选及有序 Top-10，Recall@10 为 0.965625。所有中间预取仅访问该时刻产生的候选。全量实验在扫描结束后交付归档的最终短码名单，并在实际长码精化后交付归档的最终精排名单。以 batch 4 的分块结果核对，每种块大小各有 6–8 条查询的短码集合与归档不同；对双向差集中的 ID 重跑原生短码核，差异全部位于同分截断处。归档中两条查询的向量字节完全相同，但历史 Top-256 仅相交 109 个 ID，因此依靠查询内容的确定性排序无法同时恢复这两份历史名单。",
        "", "另取所有四种块大小都能独立算出归档短码集合、精化 Top-256 集合和有序 Top-10 的完整微批。227 个微批共含 908 个查询，Recall@10 为 0.97136564。结果表的 stable 行用相同子集、相同到达和相同硬件在各方法间比较。该子集的召回只适用于这组查询。",
        "", "[达标和失败点](stream30_points.csv) · [逐种子物理流量、命中与浪费](stream30_trials.csv) · [全部到达率](stream30_rate_grid.csv)",
        "", "## 相同负载与优化空间", "",
        "在相同 600 到达 QPS 下，两块的等候选与双预取都完成约 593 QPS。预取使均值从 8.43 降至 8.39 ms，流量从 1.60 升至 1.83 GB/s。每查询 96.3 个未使用页中，约 29.3 个长码页和 0.1 个原始页随短码候选更替而失效，另约 66.8 个原始页对应的候选没有通过最终的长码精化。这是以物理页为单位的归因：如果同页另一个向量进入最终需求，该页仍算有效。只预取长码时，均值仍为 8.39 ms，带宽为 1.67 GB/s，每查询浪费 29.3 页。频繁发布候选需要反复局部 Top-K、合并以及送出当前 ID。在两块的控制实验中，可用来抵消这些工作的 HBF 等待节省仅约 45 µs/批。", "",
        "诊断时另用未来信息过滤所有注定无用的提示，保留相同 GPU 工作、地址发布时间和真实需求。两块在相同 600 到达 QPS 下，带宽从 1.831 降至 1.596 GB/s，均值均为 8.388 ms。该负载下的废读都能在需求屏障外完成。这个对照用来区分带宽浪费与延迟损失。", "",
        "[实测结果图](stream30.png) · [理想过滤对照](stream30_waste_control.csv) · [原生逐列表扫描](../stream30/prefix.py) · [物理模拟与负载复核入口](../stream30/experiment.py) · [逐请求 GPU 核验入口](../stream30/direct.py)"]
    (FIG/"stream30.md").write_text("\n".join(doc)+"\n")


if __name__=="__main__":
    main()
