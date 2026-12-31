# E033 交接记录

2026-12-22 UTC。完成 T109–112，F309–314，H047、H048 均在配置内得到支持。建议保留当前实现，进行固定总刷新代价的延迟隔离对照。产品预测仍需实测数据。

## 角色与依据

- T109 params33 核查了规范、论文与历史参数。见[来源与边界](handoff-sources.md)。
- T110 clock33 只读检查了 E031 和 E032，提供时钟复用建议，协调者在此归档。35k 对应 E031 确认轮 early_262144，复用其 [相对就绪时间](../E031_spann-segment-submit/results/replay-confirm-001/raw/gates.csv) 和 [工作量](../E031_spann-segment-submit/results/replay-confirm-001/raw/timeline.npz)。冻结生产费用和相对门槛，因刷新而变动的发令、返回写、双评分段就绪、释放和下一批准入均随事件推进。E032 的 1,024 个独立 bank 是另一项并发假设，跨实验的绝对 QPS 差额不能用于归因。
- T111 verify33 编写 [独立检查及说明](verification/review.md)，复核计数、页身份、答案、时间与资源约束，校验已归档表。协调者再次执行四组检查，全部通过。
- T112 协调者负责 [C++ 时钟和控制器](code/)、输入校验、锁定运行、[分析表](analysis/)、[图](figures/refresh.png)、README、实验与项目登记。参见 [实验结论与完整命令](README.md)。

## 运行与恢复

基线 c58dd196480cca6343c08d92487a59fa3953a584 和已存在的本地实验。无 GPU 预留或 GPU 实测。CPU 使用 /tmp/anns-hbf-e031-cpu.lock，最多两个工作线程。编译器为 g++ 13.3，Python 3.12.3。每次 run.json 记录原始输入、快照与输出哈希。命令按各次封存版本保存，恢复以 [configs/versions](configs/versions/) 为准。

|归档|目的|状态|
|---|---|---|
|[check-001](results/check-001/run.json)|回归、零初值、一次主表重复|完成|
|[sweep-001](results/sweep-001/raw/run.log)|主对照原始断言|失败，保留，未汇总|
|[sweep-002](results/sweep-002/run.json)|修正排空检查后完整重放|完成|
|[isolate-001](results/isolate-001/run.json)|排他范围配对|完成|
|[open-001](results/open-001/run.json)|开放到达，拆分服务与排队|完成|
|[refine-001](results/refine-001/run.json)|34k 和 10 ms 附近加密|完成|

本次改动限于 experiments/E033_spann-refresh、tasks/T109.yaml 至 T112.yaml、PROJECT.md 的 E033 条目。所有原始输出保持原样。下一条核查命令如下。

```bash
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate . --experiment E033 --strict
```

下一次对照需要保留同等后台工作和同一组触发页，同时记录最后一个必需页到达时尚未评分的数量、在途缓冲、溢出和合并时间。没有器件标定前继续以条件曲线沟通。

## 2026-12-22 文献补查

[前台读等待与整块工作量](analysis/refresh-latency.md)，F318–319。未改初始实验配置或归档。下一次对照保持总写擦与旧页读出不变，单独控制连续停读粒度。原 T111 的复核范围保持不变。

2026-12-28 T223，F432。复用原始事件和逐批记录，核对百万次阈值与十万次敏感性。[配对数据与复算](../../docs/research/fast28-refresh-20261228/README.md)。后续如验证调度收益，应固定总维护量并计入排空，保持原始数据不变。
