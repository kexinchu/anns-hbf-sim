# E031 交接与复现

硬件性能采集前先加载仓库 GPU 环境并持 30M GPU 项目锁；两次 GPU 采集在不同进程中进行。以下命令在仓库根目录运行，所有例子使用新的 run ID。收据、源码快照、标准输出和逐批结果保存在各自的 `results/<ID>/`，不能覆盖已有 ID。CPU 对照使用同一配置中的 CPU 锁。完整数据路径、基础代码和哈希见[数据清单](configs/inputs.json)。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=experiments/E031_spann-segment-submit
P=.venv/bin/python
R="$E/results"
record() { "$P" -B "$E/code/record.py" "$@"; }

record repro-scores gpu "$P" -u -B "$E/code/scores.py" '{raw}'
record repro-live gpu "$P" -u -B "$E/code/live_prefix.py" '{raw}'
record repro-gpu gpu "$P" -u -B "$E/code/gpu.py" '{raw}'
record repro-confirm gpu "$P" -u -B "$E/code/gpu.py" '{raw}' --reverse
record repro-canary cpu "$P" -u -B "$E/code/unit_replay.py" --archive
record repro-main cpu "$P" -u -B "$E/code/replay.py" --gpu-raw "$R/repro-gpu/raw" --extra-bytes 648 --out '{raw}'
record repro-repeat cpu "$P" -u -B "$E/code/replay.py" --gpu-raw "$R/repro-confirm/raw" --extra-bytes 648 --out '{raw}'
record repro-probe gpu "$P" -u -B "$E/code/contention_probe.py" '{raw}'
record repro-verifyscores cpu "$P" -u -B "$E/verification/scores.py" "$R/repro-scores/raw"
record repro-rank cpu "$P" -u -B "$E/verification/rank.py" "$R/repro-main/raw" "$R/repro-repeat/raw"
```

- 只用本地存储作为正确性夹具。高延迟磁盘上可并行使用 `code/prefetch_fixture.py <scores运行目录>` 给正在读取的列表文件发送只读预取建议。它只影响验证所用的墙钟时间。正式生产图计时不从文件读回传向量。
- `code/segmented.py` 和 `code/segment.cu` 提供真实设备流中的分段生产者；`plan.ranges[i]` 带有 epoch、有序截止槽和本批总页数。整批复用 E030 原协议。复用工作区前需完成消费，使用新 epoch。控制器按信用决定何时执行有效区间中的请求。
- `code/scores.py` 与 `code/score_check.cu` 对全轨迹重放真实数据、比较 FP32 距离及原查询序的完整排序键。`code/live_prefix.py` 连接 CAGRA 的真实列表、设备元数据、独立 CUDA 流读者和完整本地 CQ。`code/contention_probe.py` 是独立的本地显存竞争诊断。
- `code/clock.cpp` 与 `code/replay.py` 对相同两遍实测分别从头推进控制器，保留批内每段条件就绪、首末实际发令和精排/HBM 账单。具体字段和两种基线见[时钟交接](handoff-replay.md)。第四个候选发布粒度 524,288 与原评分粒度相同，其他三档仅改变生产者。
- `analysis/tables.py` 重建各遍和两遍合计的 CUDA 配对表、HBF 关键路径比较及选择表。用 matplotlib 运行 `analysis/figure.py` 可重建图。两轮对照使用相同输入，不能把重复查询当作新的统计样本。

[GPU 实现与测试](handoff-gpu.md) · [独立审查](verification/review.md) · [结果与下一步](README.md)

早期计时预检失败的原始收据为 gpu-smoke-001。后续时钟检查保留每 trial 的原始时戳，允许最后一个有效门铃与图尾同 tick，两者严格倒序仍会终止运行。已完成的原始收据保持不变。

共归档 21 次运行，20 次完成；8 次 GPU 启动器总持锁 596.35 秒，包含准备、实际数据回传验证及失败预检。全轨迹与 GPU 核验收据为 verify-scores-001、verify-index-001；两种发令基线在 replay-001 和 replay-confirm-001 中，最优点由 verify-clock-001 的独立堆重放 31,143,678 次真实地址的感测请求。确认轮图尾对齐敏感性保存在 tail-sensitivity-001；采用旧的最后有效门铃锚点，early 的 262,144 档得到 35,295.13 QPS，图尾校准为 35,295.09 QPS。live-001、probe-001 和相应 verify 收据分别验证跨流可见性及本机显存并发诊断。项目收录 F302–305、D021。

后续在有实际设备队列的目标卡上配对 262,144 页和同样立即发布的整批。分别计入 GPU 生产阶段与回传重叠导致的额外延迟、门铃传递时间，以及开放到达负载的尾延迟。现有模型给出的平均批周期余量为 0.72 µs。
