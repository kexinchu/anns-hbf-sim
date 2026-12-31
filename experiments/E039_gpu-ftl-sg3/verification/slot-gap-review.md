# T191 · B64/W2 双槽回传空档独立复核

**PASS，限于 F409 的既有只读模拟时钟。** 2026-12-25 UTC。按 [T190 的分析范围](../analysis/slot-gaps.md)，独立使用 [E039 pipeline-001](../results/pipeline-001/run.json) 和 [E046 wire64-001](../../E046_motivation-sg3/results/wire64-001/run.json) 的两遍原始账单，未调用 T190 计算程序。两遍均为相同 LAION 30M 固定 1,024 条查询、16 批、每批两组、7 GiB、FP32 普通列表、GPU FTL、全页回传。前序[质量与时序核对](pipeline-review.md)保留。此次无硬件重测，无刷新或后台迁移。

## 核对方法

对两份运行回执检查完成状态和退出码，核实八份输入的 SHA-256。两实验的组时刻逐字节相同，E046 的统计量去掉新增的 `wire_any_ps` 后与 E039 完全相同。归档[调度逻辑](../results/pipeline-001/raw/scheduler.cpp)在首发时记录 `first`，一组最后一个 GPU 落位确认时记录 `ready`，评分结束后才在 `end` 释放槽。每个 tick 为 1/3 ps，链路实际供数时间来自 E046 至少一条通道发送数据的时间并集。

两遍合计 30 个批间隙均有以下顺序。下一批已经完成前端，当前批第二组收齐时第一组仍在评分。第一组评分结束时两槽都在用，当前页请求已经耗尽。第一组释放后下一批才能发首条命令。取下批首发与当前批第二组收齐的差值，以第一组释放时刻分成“等槽”和“释放至首发”。每批两组的首发至收齐区间相交，跨批区间互斥，因此可直接累加每批第一组首发至第二组收齐的时长，再扣除整个供数并集，得到窗口内未传数时间。

## 复算结果

| 项目 | 第 1 遍 ms | 第 2 遍 ms | 两遍合并占比 |
|---|---:|---:|---:|
| 实际回传 | 19.272152 | 19.272152 | 73.315527% |
| 启动至第一条命令 | 0.489171 | 0.483034 | 1.849241% |
| 批间等首槽评分释放 | 5.711569 | 5.693800 | 21.694272% |
| 槽释放至下批首发 | 0.082232 | 0.081898 | 0.312193% |
| 首发至最后落位确认区间内无回传 | 0.129539 | 0.129539 | 0.492796% |
| 末批收齐后至全部返回 | 0.613808 | 0.614287 | 2.335973% |
| 全程 | 26.298470 | 26.274710 | 100% |

等首槽评分释放每处平均 380.179 µs，占未回传时间的 **81.299%**。释放至下批首发每处平均 5.471 µs。窗口内未传数包含设备启动、间隙、末页传完至 GPU 落位等开销，无法单独给出 NAND 感测时间。首尾 4.185% 与此短流长度有关。各项占比按两遍总时长合并，表中分项舍入后可能有尾差。

## 复现核查

从项目根目录以 `python3 -B` 执行以下标准库代码，退出码 0，所有断言通过。未重跑性能实验。

```python
from pathlib import Path
from collections import Counter
import csv, hashlib, json

base = Path("experiments")
total = Counter()
for r in (0, 1):
    a = base / f"E039_gpu-ftl-sg3/results/pipeline-001/raw/w2s2-r{r}"
    b = base / f"E046_motivation-sg3/results/wire64-001/raw/r{r}"
    for d in (a, b):
        receipt = json.loads((d.parents[1] / "run.json").read_text())
        assert receipt["status"] == "completed" and receipt["exit_code"] == 0
        for f in (d / "groups.csv", d / "stats.json"):
            assert hashlib.sha256(f.read_bytes()).hexdigest() == receipt["raw_sha256"][str(f)]
    assert (a / "groups.csv").read_bytes() == (b / "groups.csv").read_bytes()
    stats = json.loads((b / "stats.json").read_text())
    c = Counter(wire=3 * stats.pop("wire_any_ps"), wall=stats["wall_ticks"])
    assert stats == json.loads((a / "stats.json").read_text())
    with (a / "groups.csv").open() as fp:
        g = [{k: int(v) for k, v in x.items()} for x in csv.DictReader(fp)]
    assert len(g) == 32 and g[-1]["end"] == c["wall"]
    c["head"] = g[0]["first"]
    c["tail"] = c["wall"] - g[-1]["ready"]
    for i in range(0, 32, 2):
        x, y = g[i:i+2]
        assert x["batch"] == y["batch"] == i // 2 and (x["group"], y["group"]) == (0, 1)
        assert x["first"] < y["first"] < x["ready"] <= x["start"] <= x["core"]
        assert x["core"] < y["ready"] < x["done"] == x["end"] <= y["start"] < y["end"]
        c["inner"] += y["ready"] - x["first"]
        if i + 2 < len(g):
            z = g[i+2]
            assert z["publish"] < y["ready"] < x["end"] < z["first"]
            assert (x["slots"], x["live"]) == (2, 0)
            c["hold"] += x["end"] - y["ready"]
            c["issue"] += z["first"] - x["end"]
    c["inner"] -= c["wire"]
    assert min(c.values()) >= 0 and sum(c.values()) == 2 * c["wall"]
    total.update(c)
    print(r, {k: round(v / 3e9, 6) for k, v in c.items()})
print({k: round(v * 100 / total["wall"], 6) for k, v in total.items()})
print(total["hold"] / (total["wall"] - total["wire"]), total["hold"] / 90e6, total["issue"] / 90e6)
```

## 结论边界与后续

该账单能证明两槽释放规则在当前轨迹中阻止下一批继续发页。它没有证明全部等待都可消除。改变槽回收时机还会改变回传与评分争用、队列顺序和 GPU 成本。重复两遍未增加独立查询数量。若后续评估缩短槽占用的效果，应固定页流、质量、显存和接收限制，并重新核算 GPU 争用与调度费用。
