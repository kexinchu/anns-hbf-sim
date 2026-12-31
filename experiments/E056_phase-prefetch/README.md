# E056 · GPU 阶段感知的 HBF 预取限速

[中文报告](analysis/report.md) · [全配置结果](analysis/all.md) · [合并表](analysis/main.csv) · [逐遍表](analysis/passes.csv) · [同成本对照](analysis/contrasts.csv) · [独立核验](verification/review.md)

## Objective

T206 检验 H086。在 E054 四槽限三组基础上，仅改变 HBF 发页时刻和新增调度费，能否减少 GPU 回写争用，并提高相同答案下的 QPS 与有效带宽。

## Hypothesis & falsification

基准为 E054 K4/L3，43,204.581 QPS、1,931.260 GB/s、417.739 µs/批 HBM 争用。参考价按每组额外 2 µs，要求吞吐和有效带宽同时高于未舍入基线、争用更低、平均延迟不超过 10 ms。对照同样的数值条件另检查逐组 GPU 计费。2,000 GB/s 单列。

## Setup

原 SG3 只读，2 µs sense、16 通道、QD 20,000，GPU 接收 3 TB/s，沿用 H200 级费用模型。7 GiB 显存上限、4 GiB 池、4 个物理槽最多同时 3 组、B64/W2、单计算流、路由优先。模型在精排与回写间计争用，路由和控制共享 HBM 的额外代价未独立标定。运行机为 Intel i7-12650H，轻量 GPU 校验为 RTX 4060 Laptop 8 GiB、驱动 595.99.02、CuPy 13.6.0。Git 基准 c58dd196480cca6343c08d92487a59fa3953a584，每个结果另保留当次源码快照及签名。

## Dataset / workload

[LAION 30M 固定工作集](../E038_anns-sg3-replay/input/contract.json)，SPANN 93/38，同一组 1,024 个查询重放两遍。每遍 11,559,448 个完整 4 KiB 页，45,773,152,256 个有效字节，9,742/10,240 命中。复用 [E054 GPU SQ](../E054_subslots/results/gpu-001/raw/checks.json) 与 [实载评分检查](../E054_subslots/results/score-002/raw/stats.json) 的有序键签名，逐遍验证页序和落位。未新增数据或重新采样，不再分发原向量。

## Baselines

[原路径](../E054_subslots/results/lead-001/raw/k4l3/)及同费用全速对照。静态限速按对应动态轨迹每遍的页数加权平均预约间隔取整，只用于离线对照。两者都保留相同命令、门铃组、并发与费用。

## Methodology

每次门铃最多 256 页，按当时可见的阶段、下一组完成水位或目标组距离，决定下次门铃最早启动时刻。已经发出的操作不会撤回。单独记录路由、等待、精排核心、前后处理和附加费的回写时长。见[预登记](configs/protocol.md)、[收费](configs/pricing.md)、[门控辨析](configs/guard.md)、[追加档位](configs/refine.md)、[逐组配对](configs/paired.md)。

## Reproduction

在仓库根目录用原始归档重建主表、完整表与图，不占用 GPU。

```bash
E=experiments/E056_phase-prefetch
.venv/bin/python -B "$E/code/summarize.py"
.venv/bin/python -B "$E/code/tables.py"
.venv/bin/python -B "$E/code/plot.py"
```

全运行命令和软件环境见 [runs.csv](analysis/runs.csv) 与各 `results/<ID>/run.json`。使用全新运行编号，原始制品不覆盖。GPU 启动前加载 `experiments/E047_h200-comparison/code/env.sh`。录制器按类型取得 GPU 30M 锁或 CPU E031 锁，两遍至多两个 CPU 工人。每遍的 `receipt.json` 保留实际命令、输入和全部输出哈希。大文件在 `build/e056-phase/<run>/<case>/r{0,1}`，包括门铃、每页发送和 ACK 的时刻差分、ACK 顺序与每个门铃的决策快照。时间为 1/3 ps 整数 tick。下面示例在新空目录复算逐组计价的一遍。

```bash
E=experiments/E056_phase-prefetch
D=build/e056-phase
O=$(mktemp -d "$D/check-XXXXXXXX")
X="$E/results/paired-001/raw/guard2400w75xpaired"
flock /tmp/anns-hbf-e031-cpu.lock "$E/results/build-003/raw/replay" calendar 4 3 0 \
  build/e054-subslots/gpu-001/k4/commands0.bin "$X/fees.csv" "$O/r0" guard 7200 75 "$X/extra.csv"
for f in ack.u32 send_dt.u32 ack_dt.u32 groups.csv stats.json phase.csv decisions.csv bells.csv; do
  cmp "$O/r0/$f" "$D/paired-001/guard2400w75xpaired/r0/$f"
done
```

## Results

- **F426**　按 2 µs/组，精排时预约 2.4 ns/页并以相邻组 75% 水位保护得到 43,208.01 QPS，比基线高 0.008%。按实际逐组控制差额计价后低于基线。
- **F427**　[本机逐组计时](results/price-001/raw/paired.csv)后，阶段和保护均低于基线。同预算下动态保护优于静态，但大幅限速把回写移入 GPU 等页时段。路由原先已以约 2,475 GB/s 接收，不能吸收大量额外数据。
- **F428**　[审核上界](verification/roof.log)表明固定成本和组序下无法达到 2 TB/s。[完整时钟核对](analysis/parity.csv)保留单次同组 ACK 顺序差异。

![回写按阶段归属](figures/write-windows.png)

## Analysis

[报告](analysis/report.md)给出逐批时间守恒、路由供数、等待迁移及费用敏感性。静态点和所有退化点见[全表](analysis/all.md)。闭环均值与 P99 均不含外部排队，经验 P99 取 32 批最大值。

## Conclusion

H086 仅在预设参考价下勉强满足。逐组观测控制费反转这一结果，现有证据不支持替换 E054。当前费用和短流条件下，单靠改变发页时间无法跨过 2 TB/s。

## Verification

T207 独立核对输入、门铃、逐页发令和完成、费用、两套时钟及汇总报告。两档保护回放合计 32 个文件中 31 个逐字节一致，唯一差异为同组两页同刻到达的相邻 ACK 次序，时间与性能不变，见[回调记录](results/tie-001/raw/arrivals.csv)。见[独立审核](verification/review.md)。

## Next steps

保留 E054 作为性能参照。如后续研究更低开销的控制路径，需同时标定发布时延及路由与精排的 HBM 互扰。先以此处等费用对照为检查项。
