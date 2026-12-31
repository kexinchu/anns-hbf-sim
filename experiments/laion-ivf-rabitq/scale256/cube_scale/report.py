"""Rebuild the cube comparison and compact operating-point tables from archived trials."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figure"
RUN = HERE.parents[3] / "build" / "cube_scale"
SIZES = (1, 10, 30)
POLICIES = ("serial", "natural", "paired")
DESIGNS = ("fixed", "feedback")
SCHEDULE_NAMES = ("串行", "自然流水", "主动配对")
REFS = ("vram-exact", "dram", "nvme")
COLORS = ("#197c83", "#d27c3d")
DARK = "#18303c"
MUTED = "#485d66"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def qualification_table(hbf, refs):
    rows = []
    for r in hbf:
        rows.append(dict(system="hbf", status="qualified", source="cube replay", **r))
    for r in refs:
        if r["system"] not in REFS:
            continue
        rows.append(dict(size_m=r["size_m"], system=r["system"], design=r["implementation"],
                         status=r["status"], source="strong_scale.csv", b=r["batch"],
                         offered_qps=r["offered_qps"], completed_qps=r["completed_qps"],
                         mean_ms=r["mean_ms"], tier_GBps=r["tier_GBps"],
                         memory_gib=r["peak_gib"], recall=r["recall"],
                         observed_completed_qps=r["observed_completed_qps"],
                         observed_mean_ms=r["observed_mean_ms"], observed_tier_GBps=r["observed_tier_GBps"],
                         observation=r["observation"]))
    write(FIG / "cube_scale.csv", rows)


def configuration_table():
    # Show the two-seed failure immediately above the winner, or the two-seed
    # trial with the lowest worst-seed latency if the configuration never passed.
    keys = ("size_m", "design", "policy", "b", "workers")
    confirmed = defaultdict(lambda: defaultdict(list))
    for r in read(RUN / "all_trials.csv"):
        if r["phase"] == "confirmation":
            confirmed[tuple(r[k] for k in keys)][int(r["offered_qps"])].append(r)
    rows = read(RUN / "configurations.csv")
    for row in rows:
        by_rate = confirmed[tuple(row[k] for k in keys)]
        for pair in by_rate.values():
            assert len(pair) == 2
        failures = {rate: pair for rate, pair in by_rate.items() if any(r["passed"] == "False" for r in pair)}
        if not failures:
            continue
        if row["offered_qps"]:
            higher = [r for r in failures if r > float(row["offered_qps"])]
            if not higher:
                continue
            rate = min(higher)
        else:
            rate = min(failures, key=lambda x: max(float(r[k]) for r in failures[x] for k in ("mean_ms", "late_mean_ms")))
        pair = failures[rate]
        row["failed_offered_qps"] = rate
        for k in ("completed_qps", "mean_ms", "tier_GBps", "ready_issue_mean", "outstanding_mean"):
            row["failed_" + k] = mean(float(r[k]) for r in pair)
        for k in ("mean_ms", "late_mean_ms"):
            row["failed_worst_seed_" + k] = max(float(r[k]) for r in pair)
        row["failed_min_seed_completion_ratio"] = min(float(r["completed_qps"]) /
                                                      float(r["realized_offered_qps"]) for r in pair)
    write(FIG / "cube_scale_configurations.csv", rows)


def reference_text(r):
    if r["status"] == "qualified":
        return f"{float(r['completed_qps']):,.0f} QPS  ·  {float(r['mean_ms']):.2f} ms"
    if r["status"] == "no passing load":
        return f"未达标    {float(r['observed_completed_qps']):.1f} QPS  ·  {float(r['observed_mean_ms']):.2f} ms"
    return {"VRAM capacity": "超出 7 GiB 显存", "DRAM capacity": "超出本机约 31 GiB 主存"}[r["status"]]


def figure(hbf, refs, live=False):
    for weight in ("Regular", "Bold"):
        font_manager.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": DARK, "font.size": 10, "axes.axisbelow": True})
    data = {(int(r["size_m"]), r["design"], r["policy"]): r for r in hbf}
    ref = {(int(r["size_m"]), r["system"]): r for r in refs if r["system"] in REFS}
    plt.figure(figsize=(13.3, 8.6), facecolor="white")
    fig = plt.gcf()
    fig.text(.055, .961, "LAION 分层检索的吞吐与 HBF 带宽", fontsize=23, weight="bold", va="top")
    origin = "逐请求执行 GPU 与模拟 HBF 在线复核" if live else "实测 GPU 阶段与 HBF 模拟回放"
    fig.text(.055, .905, origin + "    /    显存 7 GiB    /    固定 Top-256 精排    /    端到端均值 ≤ 10 ms", fontsize=11, color=MUTED)
    fig.legend([Patch(facecolor=c) for c in COLORS], ["固定 Top-256", "按页反馈，全读 256"],
               loc="upper right", bbox_to_anchor=(.955, .968), ncol=1, frameon=False, fontsize=10)
    grid = fig.add_gridspec(2, 3, left=.072, right=.969, top=.823, bottom=.351, hspace=.51, wspace=.25,
                            height_ratios=(1.15, .85))
    for col, n in enumerate(SIZES):
        for i, metric in enumerate(("completed_qps", "tier_GBps")):
            ax = fig.add_subplot(grid[i, col])
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#bac6c9")
            ax.tick_params(axis="both", length=0, pad=4, labelsize=9)
            ax.grid(axis="y", color="#dbe4e4", linewidth=.65)
            top = 0
            for j, design in enumerate(DESIGNS):
                vals = [float(data[n, design, p][metric]) for p in POLICIES]
                top = max(top, *vals)
                bars = ax.bar([x + (j-.5)*.38 for x in range(3)], vals, .34, color=COLORS[j], zorder=3)
                for bar, val in zip(bars, vals):
                    txt = f"{val:,.0f}" if i == 0 else f"{val:.2f}"
                    ax.annotate(txt, (bar.get_x()+bar.get_width()/2, val), xytext=(0, 3),
                                textcoords="offset points", ha="center", fontsize=8, color=DARK)
            ax.set_ylim(0, top * (1.20 if i == 0 else 1.32))
            ax.set_xlim(-.5, 2.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}" if val < 1000 else f"{val/1000:g}k"))
            ax.set_xticks(range(3), SCHEDULE_NAMES)
            if i == 0:
                recall = float(data[n, "fixed", "serial"]["recall"])
                ax.set_title(f"{n}M   ·   Recall@10  {recall:.2%}", fontsize=12, weight="bold", pad=9)
            if col == 0:
                ax.set_ylabel("完成吞吐（QPS）" if i == 0 else "端到端带宽（GB/s）", labelpad=4)
    fig.text(.055, .287, "复用实机对照", fontsize=14, weight="bold")
    fig.text(.176, .288, "各规模列出最高达标完成速率及平均延迟。30M NVMe 列出实测未达标诊断点。", fontsize=10, color=MUTED)
    axes = fig.add_axes([.055, .096, .907, .163])
    axes.set_axis_off()
    table = axes.table(cellText=[[f"{n}M", *(reference_text(ref[n, s]) for s in REFS)] for n in SIZES],
                       colLabels=["数据规模", "全显存", "GPU + DRAM", "GPU + NVMe"], colWidths=[.105,.245,.275,.375],
                       cellLoc="left", colLoc="left", bbox=(0,0,1,1))
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, _), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#e7eeee" if r == 0 else ("#f4f7f7" if r % 2 else "white"))
        if r == 0:
            cell.get_text().set_weight("bold")
    fig.text(.055, .058, "HBF 带宽按返回的 4 KiB 物理页字节除以完整计时窗。独立连续供页校准值为 3,072 GB/s。各列独立刻度。", fontsize=9.5, color=MUTED)
    fig.text(.055, .028, "1M 与 10M 的长码全部驻留显存，自然流水和主动配对等价。30M 主动配对至多等待 2 ms，使不同查询的长码和精排读并发。", fontsize=9.5, color=MUTED)
    fig.savefig(FIG / ("cube_live.png" if live else "cube_scale.png"), dpi=175)
    plt.close(fig)


def main():
    hbf = read(RUN / "summary.csv")
    refs = read(FIG / "strong_scale.csv")
    assert len(hbf) == 18 and len({(r["size_m"], r["policy"], r["design"]) for r in hbf}) == 18
    qualification_table(hbf, refs)
    configuration_table()
    figure(hbf, refs)
    live_points = FIG / "cube_live_points.csv"
    if live_points.exists():
        points = read(live_points)
        if len(points) == 18 and all(p["status"] == "qualified" for p in points):
            figure(points,refs,live=True)


if __name__ == "__main__":
    main()
