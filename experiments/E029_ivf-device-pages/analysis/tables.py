"""Render the human-readable comparison from the archived E029 CSV files."""
import argparse
import csv
import json
import os
from pathlib import Path


NAMES = {"host": "主机 NumPy", "native_host": "主机 C++",
         "device": "GPU 整页", "device_span": "GPU 连续区间"}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("stages", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = {(r["policy"], r["pass"]): r for r in read(args.replay / "summary.csv")}
    pairs = [r for r in read(args.replay / "pairs.csv") if r["pass"] == "all"]
    stages = {r["policy"]: r for r in read(args.stages) if r["pass"] == "all"}
    sweep = {(int(r["sense_us"]), int(r["qd"]), r["policy"]): r
             for r in read(args.sweep / "sensitivity_summary.csv") if r["pass"] == "all"}
    lines = ["# E029 · 同查询配对结果", "", "## 默认 20 µs、QD 20,000", "",
             "同一批 4 条查询，单批在途。两遍重复同一组 1,024 条查询。端到端为本机检索与各策略实测软件耗时加模型等待，GB/s 采用十进制。", ""]
    rows = []
    for arm, name in NAMES.items():
        r = summary[arm, "all"]
        rows.append([name, *(f"{float(summary[arm,p]['qps']):,.2f}" for p in ("0","1","all")),
                     f"{float(r['mean_ms']):.3f}", f"{float(r['p99_ms']):.3f}",
                     f"{float(r['inflight_pct']):.3f}%", f"{float(r['useful_e2e_GBs']):.4f}"])
    lines += table(["策略", "QPS 遍 1", "QPS 遍 2", "合并 QPS", "平均批 ms", "P99 批 ms",
                    "在途时间", "有效记录 GB/s"], rows)
    lines += ["", "有效记录字节按每张独立长码记录 512 B、原向量 1,024 B 计。长码解码实际使用 460 B。原始汇总另列感测、链路和解码字节。", "",
              "## 配对差值", ""]
    lines += table(["对照", "变体", "QPS 变化", "每批平均省 µs", "每批中位省 µs", "变体更快批数"],
                   [[NAMES[r["baseline"]], NAMES[r["policy"]], f"{float(r['paired_qps_gain_pct']):+.2f}%",
                     f"{float(r['paired_mean_latency_saving_us']):+.2f}",
                     f"{float(r['paired_median_latency_saving_us']):+.2f}", f"{r['wins']}/{r['batches']}"]
                    for r in pairs])
    lines += ["", "## 阶段耗时", "", "单位为 µs/批。初筛含软件调度，规划含同步或设备排序和提交。端点代理时间已扣除。", ""]
    cols = ["scan_us", "plan_total_us", "refine_us", "rank_us", "wall_tail_us", "media_us", "cycle_us"]
    lines += table(["策略", "初筛", "两次发页", "长码细排", "L2 排序", "其余墙钟", "HBF", "总计"],
                   [[name, *(f"{float(stages[arm][k]):,.2f}" for k in cols)] for arm,name in NAMES.items()])
    lines += ["", "## 感测延迟和队列深度", "",
              "每格沿用原页序、实测发页耗时和两阶段因果顺序，介质仲裁仅替换两项参数。三条整页路径对同一批的介质等待相同。", ""]
    rows = []
    for sense in (5,20,80):
        for qd in (128,512,20000):
            r = sweep[sense,qd,"device"]
            qps = [float(sweep[sense,qd,arm]["qps"]) for arm in ("host","native_host","device")]
            rows.append([str(sense), f"{qd:,}", f"{float(r['mean_media_wait_us']):,.2f}",
                         *(f"{v:,.1f}" for v in qps), f"{100*(qps[2]/qps[1]-1):+.2f}%",
                         f"{float(r['inflight_pct']):.2f}%"])
    lines += table(["感测 µs", "页 QD", "两波等待 µs/批", "NumPy QPS", "C++ QPS", "GPU QPS",
                    "GPU 相对 C++", "GPU 路径在途占比"], rows)
    manifest = json.loads((args.replay / "replay_manifest.json").read_text())
    live_batches = next(Path(p) for p in manifest["sha256"] if Path(p).name == "batches.csv")
    dirs = (live_batches.parent.parent, args.replay.parent, args.sweep.parent)
    links = [f"[{title}]({os.path.relpath(d, args.output.parent)}/)"
             for title, d in zip(("正式采集", "默认回放", "九点扫描"), dirs)]
    lines += ["", "九点扫描覆盖整页控制器。区间读取的字节和感测时间在默认配置单独对比。",
              "", " · ".join(links), ""]
    args.output.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
