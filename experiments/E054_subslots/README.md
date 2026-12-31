# E054 · SPANN 分组回收与在途限制

[研究报告](analysis/report.md) · [26 档合并表](analysis/main.csv) · [逐遍数据](analysis/passes.csv) · [逐组耗时](analysis/gaps.csv) · [独立审核](verification/review.md)

## Objective

T196 检验 H084。在同一 4 GiB 池内独立释放多个小槽，计入控制、增量精排和回写争用后，能否超过 E053 按批校准的 43,039.88 QPS、1,923.90 GB/s，并保持均值不超过 10 ms。2,000 GB/s 单独判断。

## Results

**主价下只能小幅提高，压力下增益消失。** 4 个物理槽最多同时占 3 组得到 43,204.58 QPS、1,931.26 GB/s、供数 81.42%、均值 2.902 ms、经验 P99 3.645 ms。对 E053 增长 0.38%，高价组降至 42,887 QPS。8 槽限 2 组用 1 GiB 活动空间维持约 42,984 QPS。全程仍为模型，缩小池仅在本机 GPU 验证落位安全。

![小槽与活动组上限](figures/subslots.png)

## Analysis

- **F415**　主价下 K4/L3 取得最高吞吐，K8/L3 的供数时间占比最高。详见[合并表](analysis/main.csv)。
- **F416**　回写竞争抵消部分等待收益，控制高价下优势消失，固定计价的 2 TB/s 乐观边界见[报告第 3–5 节](analysis/report.md)与[独立审核](verification/review.md)。
- **F417**　1 和 3 GiB 缩小池的[地址探针](results/remap-001/raw/checks.csv)验证了同址安全。完整端到端重放仍预留 4 GiB。

## Setup

使用本机 RTX 4060 Laptop 计量 GPU 分项，端到端由 H200 级计算模型与 SG3 只读 HBF 逐页重放。16 通道、4 KiB 全页、2 µs 感测、滚动 QD 20,000。硬件及软件环境见各次运行回执。

## Dataset / workload

- 固定 [E038 工作集](../E038_anns-sg3-replay/input/contract.json) 和 [E053 参照](../E053_slot-flow/README.md)，LAION 30M、普通整页 93/38、B64/W2、7 GiB、SG3 只读、H200 级时价、同序的 1,024 个查询重放两遍。相同有序 Top-10、每遍 9,742 次命中。没有新下载或重采样。检查原始输入与路径见 [GPU 校验输入](results/gpu-001/raw/inputs.json)、[精排校验输入](results/score-002/raw/inputs.json)。数据授权范围沿用原始项目，本目录不分发底层向量。

## Methodology

- [预登记](configs/protocol.md)、[定价](configs/pricing.md)、[门控](configs/gate.md)、[缩小池探针](configs/remap.md)。K 表示等分槽数，L 表示已发未收回的最大组数，Gm 表示下一批允许提前发出的组数。默认 L=K、无额外门控。nom 为只加控制费的未校准消融，zero 为仍计实测控制差的低价，high 为 20 µs 预算。三个后缀均不参与主价排名。
- 主时钟每批 GPU 成本按路由、前后处理、空载精排、HBM 争用及等页之和计算。页流空档可与 GPU 工作重叠，两套时间账各自守恒。有效字节数 45,773,152,256 B/遍，QPS 和有效带宽使用两遍总量除以合计墙钟，供数使用 HBF 传输并集除以墙钟。P99 为 32 批最大值。模型没有真实 H200 上的前端回写干扰测量。

## Reproduction

在仓库根目录执行。无需 GPU 或重开模拟即可从已归档运行重建数据表与图。

```bash
E=experiments/E054_subslots
.venv/bin/python -B "$E/code/summarize.py"
.venv/bin/python -B "$E/code/plot.py"
```

完整命令见 [运行清单](analysis/runs.csv)，每个 `results/<ID>/run.json` 都保存精确命令、锁、环境与 SHA-256，`raw/source` 保留当次代码。旧运行不能覆盖。复核单一配置可直接读取归档的二进制、GPU SQ 和时价，使用新的空输出目录重放。以下示例运行第一遍并按字节比对。

```bash
E=experiments/E054_subslots
D=build/e054-subslots
OUT=$(mktemp -d "$D/check-XXXXXXXX")
flock /tmp/anns-hbf-e031-cpu.lock "$E/results/build-002/raw/replay" calendar 4 3 0 \
  "$D/gpu-001/k4/commands0.bin" "$E/results/lead-001/raw/k4l3/fees.csv" "$OUT/r0" 0
for f in groups.csv stats.json ack.u32 bells.csv; do
  cmp "$OUT/r0/$f" "$D/lead-001/k4l3/r0/$f"
done
```

- 环境为 Intel i7-12650H、RTX 4060 Laptop 8 GiB、驱动 595.99.02、CuPy 13.6.0。GPU 会话先 `source experiments/E047_h200-comparison/code/env.sh`。用 `record.py` 持有 `build/laion-ivf/scale/data/30m.gpu.lock` 或 `/tmp/anns-hbf-e031-cpu.lock`，模拟只并行两遍，单遍单进程。图使用现有 `build/tier-frontier/plot-lib`。仓库基准版本为 `c58dd196480cca6343c08d92487a59fa3953a584`，实际运行以归档快照和校验值为准。
- 大文件保存在 `build/e054-subslots/`。命令在 `gpu-001/kK/commands{0,1}.bin`，各时钟的 `<ID>/<case>/r{0,1}` 保留完整 ACK 和门铃，摘要及哈希在对应 `raw/<case>/r{0,1}/receipt.json`。
- 共 14 个清单。gpu-001 构建命令与控制采样，score-002 运行真实 FP16 精排，remap-001 实际分配 1 与 3 GiB 探针。score-001 启动时缺少 score.py，未执行精排，随后由 score-002 完成，失败记录保留。build-001 / build-002 分别生成初始和带门控驱动，controls-001 / parity-001 固定对照。nominal-001、sweep-001、lead-001、gate-001、refine-001 分别为未校准、全价、在途、门控和敏感性，detail-001 用 EventLab 完整交叉核验。

## Verification

[T197 独立审核](verification/review.md)核对完整费用、地址、时间、结果键与两套模拟时钟。

## Conclusion

H084 在当前计价下达标。保持 E053 作为对照，单独拆小并放开并发未改善吞吐。

## Next steps

若考虑进一步节省显存，应在缩小池下重新测带真实载荷的评分和控制时间。当前的缩小池地址探针只覆盖页面映射和生命周期。
