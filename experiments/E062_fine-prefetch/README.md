# E062 · 把 SPANN 预取从 1 GiB 缩到 64 MiB

[中文报告](analysis/report.md) · [逐配置汇总](analysis/main.csv) · [逐遍结果](analysis/passes.csv) · [逐组明细](analysis/gaps.csv) · [独立审核](verification/review.md)

## Objective

T230 检验 H093。保持 HBF 物理页顺序和最终有序 Top-10，将原来四个 1 GiB 接收槽改成 64 个 64 MiB 槽，比较固定预取深度与 GPU 按阶段、就绪水位动态调整深度的收益。

## Hypothesis & falsification

主价动态策略须同时超过 E054 K4/L3 和本轮 K64 固定深度最高吞吐点，两个参照都要求 QPS 更高、每批 HBM 争用更少，且平均延迟不超过 10 ms。用未舍入值判定。2,000 GB/s 单独判断，等价于每批周期不超过 1,430.411 µs。

## Setup

采用 H200 级时价与 SG3 只读模型，2 µs sense、16 通道、3 TB/s 串行 GPU 接收、滚动 QD 20,000。7 GiB 显存上限、4 GiB 池，B64/W2。保留单计算流、路由优先、GPU 发页和落位后释放信用。主机 Intel i7-12650H，GPU 校验使用本地 RTX 4060 Laptop。代码基准 c58dd196480cca6343c08d92487a59fa3953a584，逐次快照与 SHA-256 见运行清单。没有更改旧模拟器。原计价模型只模拟精排核心与回写的 HBM 竞争，未追加路由和控制的资源竞争。

## Dataset / workload

LAION 30M 普通整页 93/38。复用 [E038 合同](../E038_anns-sg3-replay/input/contract.json)，1,024 个固定查询重放两遍，每遍 16 批、11,559,448 页，45,773,152,256 有效字节。沿用已有输入与授权范围，不另行发布原数据。标定记录见 [GPU SQ](results/cal-gpu-001/raw/checks.json)、[实载精排](results/cal-score-001/raw/stats.json)、[价格](results/cal-price-001/raw/summary.json)。每次启动都把 K4 命令的目的槽和世代映射到 K64，不动 HBF 源页，整个 SQ 必须与 GPU 生成流同签名。

## Baselines

[E054 K4/L3](../E054_subslots/analysis/report.md) 为 4 个 1 GiB 槽限 3 组。K64/L48 有同样 3 GiB 的活动容量上限，另测小深度。深度包括正在落位或尚未评分完毕的整组，包括当前评分组。已发布但尚未发出第一条命令的组单独计数。尾组按实际页数计价，仍独占一个槽。

## Methodology

- [预登记](configs/protocol.md)与[成本合同](configs/pricing.md)记录固定条件和判据。固定 L 表示每完成一组精排才放行一个新组。动态 P 在路由阶段放宽至 16，GPU 等页时放宽至 8，进入精排前收至指定上限。动态 W 根据紧邻后继组的已发布及 ACK 完整状态决定上下限。[动态 A 和 B](configs/load.md) 还读取上一已完成评分核心区间的实际回写占比，分别按 50% 和 80% 阈值收紧。收紧上限只阻止尚未启动的组，继续处理已发和正在提交的组。每次放宽从当前时刻才产生新的发布许可。
- `nom` 沿用原组总成本，`flat` 在此基础每新增一组收 2 µs，`zero` 已计本机控制测量和精排增量，仅取消控制保底，`cal` 采用实测增量和每新增一组 2 µs 两者中较高的控制费。动态反馈另列，默认每个 64 MiB 组 50 ns，在 pre 末端收费，覆盖一次水位判断和阶段更新。它与每 256 页的门铃、原有头部打分、尾部归并分别计费。[反馈时价](configs/feedback.md)另测 W 每组 51 ns 和 A 每组 137 ns。
- 两遍合计查询数和字节除以总墙钟，供数为至少一通道回传的时间并集，经验 P99 为 32 批最大值。不包含开放到达排队。

## Reproduction

在仓库根目录重算汇总与图片。

```bash
E=experiments/E062_fine-prefetch
.venv/bin/python -B "$E/code/summarize.py"
.venv/bin/python -B "$E/code/tables.py"
.venv/bin/python -B "$E/code/plot.py"
```

[运行列表](analysis/runs.csv)及各 `results/<ID>/run.json` 包含完整命令、输入签名、开发环境和源快照。GPU 持有 30M 锁，加载 E047 的 env.sh；时钟用 E031 CPU 锁，两遍至多两个进程。重跑使用全新编号。按下例在新目录复核一个固定深度点，旧记录保持不变。

```bash
E=experiments/E062_fine-prefetch
D=$(mktemp -d build/e062-recheck-XXXXXXXX)
flock /tmp/anns-hbf-e031-cpu.lock "$E/results/build-001/raw/replay" calendar 64 48 0 \
  build/e054-subslots/gpu-001/k4/commands0.bin "$E/results/fixed-001/raw/cal-l48/fees.csv" "$D/r0" fixed 48 48 0
cmp "$D/r0/groups.csv" "$E/results/fixed-001/raw/cal-l48/r0/groups.csv"
```

每组 `groups.csv` 保留原始 GPU 与回写时间，`grants.csv` 保存发布许可和 ACK 范围，`caps.csv` 与 `phase.csv` 记录窗口状态，`bells.csv` 记录门铃，`proof.csv` 保留内存检查后的 SQ、逐页发令时刻差分、ACK 顺序和落位时刻差分的 SHA-256。后三者统一是小端 32 位整数流，时间单位 1/3 ps。原始时钟不另存多份大数组。

## Results

- **F436**　原 K4/L3 得 43,204.58 QPS、1,931.26 GB/s。64 MiB 固定窗口中，3 GiB 活动上限 L48 得 38,722.41 QPS，同样预留 4 GiB 池的 L64 得 39,195.65 QPS，为扫描固定深度中最高。
- **F437**　按各自反馈判断时价，后继组水位 W2-5 得 41,020.19 QPS、1,833.62 GB/s，HBM 争用为 387.11 µs/批。附加上次回写占比的 A2-5 得 40,971.69 QPS。两者均满足 10 ms 平均延迟约束。
- **F438**　主价下新增组管理和空载评分合计 115.85 µs/批。即便取消 2 µs 组管理保底，W2-5 也仅达 42,073.29 QPS，仍低于原基线。

[全表](analysis/all.md) · [时价与 GPU 校准](cal/README.md) · [按实际反馈价分解](cal/priced.png)

![预取深度和额外成本](figures/depth-and-cost.png)

## Analysis

缩小粒度让首发至首块到齐的时间缩短，但会增加总分组数、管理成本和空载评分时间。动态水位可把部分回写从评分期移回路由期。相对原 K4/L3，路由期原本已承担同样多的回写，剩余收益不足以抵消费用。

## Conclusion

H093 未通过。主价 W2-5 比相同分组的固定选优多 4.65% QPS，比原 K4/L3 低 5.06%。2 TB/s 的独立目标也未达到。

## Verification

51 档共 102 次逐遍重放。固定 L48 和 50 ns 的 A2-5 分别由完整事件后端复核两遍，[28 份记录](analysis/parity.csv)与紧凑时钟均一致。T231 校验命令、收费、时序、结果与边界。详见[独立审核](verification/review.md)及[上界推导](verification/bound.md)。

## Next steps

在保留小块回收时，优先考虑合并多个小块的控制与评分工作。若调整计算粒度，需要独立验证 Top-10 和归属链路的真实费用。
