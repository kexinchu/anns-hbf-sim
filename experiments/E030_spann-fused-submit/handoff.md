# E030 交接

H044 通过。E022 默认之上，确认轮普通融合 / 索引融合的模型吞吐增幅为 0.46% / 0.84%。只读 SPANN 默认路线保留 E022 作为历史配对基准，索引融合可用于后续静态库对照。真实介质 FTL、更新路径与目标板卡的结论仍待验证。[完整结果](README.md) · [逐遍与两遍合计](analysis/results.csv) · [独立复核](verification/review.md)

## 重跑

在仓库根目录运行，需沿用原 30M 本地数据。以下示例会新建目录，所有已完成运行原样保留。同名 run ID 已存在时启动器拒绝覆盖。CPU 与 GPU 运行分别持项目实验锁和 30M GPU 锁。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
E=experiments/E030_spann-fused-submit
P=.venv/bin/python
R="$E/results"
record() { "$P" -B "$E/code/record.py" "$@"; }

record repro-gpu gpu "$P" -u -B "$E/code/gpu.py" '{raw}' --indexed --reverse
record repro-pairs cpu "$P" -B "$E/analysis/pair.py" "$R/repro-gpu/raw" '{raw}'
record repro-indexed cpu "$P" -u -B "$E/code/replay.py" \
    --delta "$R/repro-pairs/raw/deltas-indexed.csv" --extra-bytes 237015040 --out '{raw}'
record repro-fused cpu "$P" -u -B "$E/code/replay.py" --baseline-cache "$R/repro-indexed/raw" \
    --delta "$R/repro-pairs/raw/deltas-fused.csv" --extra-bytes 7529312 --out '{raw}'
record repro-live gpu "$P" -B "$E/code/live.py" '{raw}'
record repro-scores gpu "$P" -B "$E/code/check_scores.py" '{raw}'
record repro-boundary gpu "$P" -B "$E/code/test_submit.py"
record repro-verify cpu "$P" -B "$E/verification/verify_replay.py" --heap "$R/repro-indexed/raw"
```

静态索引使用每条完整列表的原始起点与行数，适用于不可变的 30M 布局。调用方为每个在途生产者分配其位图、SQ、槽表与 epoch，并按既有协议消费或回收槽。实时示例将选头、列表压紧、发布和本地完成接在同一设备流上。[GPU 工作者交接](handoff-gpu.md) · [回放工作者交接](handoff-replay.md) · [独立审查交接](handoff-review.md)

## 留档与验证

| 范围 | 已完成运行或文件 |
|---|---|
| 两批实时 CAGRA → SQ/CQ、预检与容量/空批/重复/复用 | live-001、gpu-smoke-001、boundary-001 |
| CUDA 三臂正式测量、独立确认及配对差额 | gpu-001、confirm-001、pairs-001、pairs-confirm-001 |
| 固定费用回归与四套 HBF 计时 | unit-001、replay-fused-001、replay-indexed-001、confirm-fused-001、confirm-indexed-001 |
| 独立全量建表检查、物理事件堆、四查询真实向量打分 | verify-gpu-001、verify-clock-001、scores-001 |
| 六个可归属核零费用反事实 | limit-input-001、free-builder-001 |
| 全局登记与派生表 | PROJECT.md、tasks/T097–T100、experiment.json、analysis/pair.py、analysis/tables.py、analysis/results.csv |

17 个运行全部完成。6 次持 GPU 锁的启动器总计 137.53 秒，含设备初始化、数据准备、检查和收据生成。独立复核从 E004 重建物理位置、从 E025/E023 复核已知答案，另用独立时钟核对索引确认轮的每一个页事件。[审查记录](verification/review.md)

下一步先在目标 GPU 上配对标定相同三臂，再验证实际设备门铃可见性、完成顺序与流控。若要超过 35,742 QPS 的局部零费用参考点，需要同时改变当前页发布以外的工作或重叠关系。优先测第一个分段可发布时间，以及回传期间精排的停顿时间，沿用相同答案、内存预算和 P99 口径。
