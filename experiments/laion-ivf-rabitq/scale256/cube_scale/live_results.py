"""Export qualifying and failing direct GPU+HBF service trials as one auditable table."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from sweep import OUT, save_csv

FIG = Path(__file__).resolve().parents[1]/"figure"


def main():
    rows = [json.loads(f.read_text()) for f in sorted((OUT/"live").glob("*.8s.json"))]
    assert rows
    save_csv(FIG/"cube_live_trials.csv", rows)
    keys = ("size_m","design","policy","b","workers","offered_qps")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    records = []
    for key,pair in sorted(groups.items()):
        n, design, policy, b, workers, rate = key
        assert {r["seed"] for r in pair} == {12933,84519}
        assert all(r["gpu_peak_gib"]<=7 and r["recall"]==pair[0]["recall"] for r in pair)
        row = dict(zip(keys,key))
        row.update(max_inflight_queries=b*workers,passed=all(r["passed"] for r in pair),
                   seeds_passed=sum(r["passed"] for r in pair),gpu_peak_gib=max(r["gpu_peak_gib"] for r in pair),
                   worst_window_ms=max(max(r["mean_ms"],r["late_mean_ms"]) for r in pair))
        for name in ("completed_qps","mean_ms","p99_ms","tier_GBps","active_GBps","ready_issue_mean",
                     "ready_issue_p95","known_time_mean","outstanding_mean","gpu_busy","media_busy","recall"):
            row[name]=mean(r[name] for r in pair)
        for name in ("ready_issue_max","outstanding_max"):
            row[name]=max(r[name] for r in pair)
        records.append(row)
    save_csv(FIG/"cube_live_summary.csv",records)
    operating = []
    for size in (1,10,30):
        for design in ("fixed","feedback"):
            for policy in ("serial","natural","paired"):
                source = "natural" if size < 30 and policy == "paired" else policy
                options = [r for r in records if (r["size_m"],r["design"],r["policy"]) == (size,design,source)]
                if not options:
                    continue
                valid = [r for r in options if r["passed"]]
                selected = max(valid,key=lambda r:r["completed_qps"]) if valid else min(options,key=lambda r:r["worst_window_ms"])
                operating.append(dict(selected,policy=policy,source_policy=source,
                                      status="qualified" if valid else "no qualified online test"))
    save_csv(FIG/"cube_live_points.csv",operating)
    labels = dict(serial="串行",natural="自然流水",paired="主动配对",fixed="固定",feedback="按页反馈")
    doc = [
        "# LAION 逐请求执行 GPU 的 HBF 复核",
        "",
        "每格使用两条独立的开放到达轨迹。重新执行所有 GPU/软件段，在模拟 HBF 返回后恢复该批，逐波核对页地址并核对有序 Top-10。单卡显存预算 7 GiB。每查询每次都精排同一组 256 个候选。所有带宽均为整个端到端窗口内返回的 4 KiB 页字节，含长码和完整向量。下表按到达率列出已执行的每组负载。",
        "",
        "| 规模 | 设计 | 调度 | batch × 槽 | 到达 QPS | 完成 QPS | 平均 ms | P99 ms | 最差均值窗口 ms | GB/s | 每次就绪页均值 | 时间平均在途页 | 达标种子 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        fields = [f"{r['size_m']}M",labels[r["design"]],labels[r["policy"]],f"{r['b']} × {r['workers']}",
                  f"{r['offered_qps']:,}",f"{r['completed_qps']:,.1f}",f"{r['mean_ms']:.2f}",
                  f"{r['p99_ms']:.2f}",f"{r['worst_window_ms']:.2f}",f"{r['tier_GBps']:.2f}",
                  f"{r['ready_issue_mean']:,.0f}",f"{r['outstanding_mean']:.1f}",f"{r['seeds_passed']}/2"]
        doc.append("| "+" | ".join(fields)+" |")
    doc += ["", "1M、10M 的长码驻留显存，主动配对与自然流水的事件序列相同，按自然流水复核结果计。达标要求两个种子的保留窗口和后半段均值都 ≤10 ms，完成速率都达到实到速率的 97.5%。P99 为两个种子的 P99 的平均。每种调度取本轮在线测到的最高达标点，真实 GPU 时钟、主机调度及离散到达率网格会影响边界。",
            "", "[全扫与计量口径](../cube_scale/README.md) · [最高工作点](cube_live_points.csv) · [逐种子记录](cube_live_trials.csv)"]
    (FIG/"cube_live.md").write_text("\n".join(doc)+"\n")
    for row in records:
        print("{size_m}M {design:8} {policy:7} {offered_qps:>6} {completed_qps:8.1f} "
              "{mean_ms:6.2f} ms {tier_GBps:6.2f} GB/s {ready_issue_mean:7.0f} pages "
              "{seeds_passed}/2".format(**row))


if __name__ == "__main__":
    main()
