# T103 独立复核交接

报告位于 [verification/review.md](verification/review.md)。独立检查均在 CPU 上运行，读取已封存的源数据与结果，不调用 E031 的生产模拟器、GPU 实现或选择程序。带锁的正式命令由协调者通过 [record.py](code/record.py) 执行；从仓库根目录，原始输入目录依次为 gpu-001/raw、confirm-001/raw、replay-001/raw、replay-confirm-001/raw 及 scores-001/raw。

| 检查 | 入口及输入 | 覆盖 |
| --- | --- | --- |
| 已延迟前缀小例 | [fixture.py](verification/fixture.py) | 第二段发令不得越过第二次发布；不同传输宽度及接收写入 |
| 两轮 CUDA 图输出 | [gpu.py](verification/gpu.py) 正式、确认 GPU raw | 实际源页/掩码、全量 SQ/CQ、slot、代数、哨兵与计时、空和拒绝 |
| 同输入评分 | [scores.py](verification/scores.py) 评分 raw | 冻结候选数、距离哈希、有序键、原始 ID、独立 E023 CPU 参考 |
| 两轮仿真 | [replay.py](verification/replay.py) GPU raw、相应 replay raw | 原始试次重新换算门控与费用、E030 锚、真实首末发令、W2、每个窗口的收费和时钟、按查询加权的 P99 |
| 逐页重放 | 在上述回放命令加 `--scenario early --heap-grain N` | 独立 E020 仿真堆重放两遍的实际 bank、通道、写入、评分及归还事件 |
| 准入与择优 | [rank.py](verification/rank.py) 正式、确认 replay raw | 严格要求两遍×两轮 QPS 和 P99 同时改善的预登记筛选，确认轮排序 |
| 并发见证与竞争诊断 | [live.py](verification/live.py) `--live` 或 `--probe` 加对应 raw | 同 GPU 跨流可见性、真实评分和 D2D 联合/单独的 11 对事件 |

独立堆引用同仓库 [E020 核验用介质模型](../E020_return-path/verification/media.hpp)，其不共享生产控制器。正式审阅结论、通过数、限制和可复核数据见报告。

## 正式结论

两轮 2,240 组成对 CUDA 测量及 311,436,780 个分臂描述符独立复核通过。全量 80,870,579 个候选 FP32 距离/臂相同，所有 10,240 组有序十邻居与归档匹配。两轮 held / early 的所有调度和费用通过；独立事件堆逐项重放确认轮 early 262,144 的 31,143,678 个请求及 128 次区间发布。[GPU 收据](results/verify-index-001/run.json) · [时序收据](results/verify-clock-001/run.json) · [评分收据](results/verify-scores-001/run.json)

262,144、524,288 均满足 early 四个遍次标准，确认轮 262,144 为 35,295.09 QPS，较同阶段整批 35,281.07 QPS 高 0.03973%，P99 少 34.142 µs。实际首发仅早 2.279 µs；余量约 0.720 µs/B64。确认轮另一种末时间锚同样通过独立收费检查，得到 35,295.13 QPS 和 4.65955 ms P99。当前模型参考点适合在这一静态 SPANN 读提交器上采用 262,144。下一步决策依赖目标设备的真实写入/前端带宽和门铃延迟。[判定收据](results/verify-rank-001/run.json) · [替代锚结果](results/tail-sensitivity-001/raw/passes.csv)
