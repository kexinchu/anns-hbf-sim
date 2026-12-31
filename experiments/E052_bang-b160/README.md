# E052 · BANG 与 SPANN 的 B160 对照

**固定 B160，L1 下 SPANN 在全部 1,024 条查询中快 10.48%，只取前六个完整批次也快 5.43%。L0 的排名随尾批和标定变化。**

[主表](analysis/main.csv) · [六个完整批次](analysis/full_batches.csv) · [原生计时重复](analysis/repeats.csv) · [逐批费用](analysis/batches.csv) · [独立复核](verification/review.md)

## Objective

为 [E050](../E050_serial-sharing/README.md) 增加原先缺少的 BANG B160 数据，使用当时的 SPANN B160 原始记录。此次只重跑 BANG。

## Hypothesis & falsification

[H082](configs/protocol.md) 检验同一 B160、平均 ≤10 ms 时 BANG 能否在 L0 和 L1 均快于 SPANN。任一级全程 QPS 不高于 SPANN 即否决。

## Setup

本机 RTX 4060 Laptop，驱动 595.99.02，Python 3.12、CUDA 与 CUPTI。沿用 E047 的 H200 级计算价格、4.8 TB/s HBM、3 TB/s 接收、7 GiB 上限和 SG3 只读模型。16 × 192 GB/s，sense 2 µs，4 KiB 整页，滚动 QD 20,000。GPU FTL，W1，关闭软件双缓冲及应用计算和读页重叠。预约、版本与命令见[六份运行记录](analysis/runs.csv)。这是本机分项标定后的模拟结果。

## Dataset / workload

LAION 30M，同一 1,024 条、512 维 FP16 查询和全库真值。六批各 160 条，尾批 64 条。BANG 保持同一 PQ128、L77、90,160 个展开节点和冻结有序结果，命中 9,737/10,240。SPANN 35 头复制列表，命中 9,735/10,240。匹配 95% 召回门槛，每种方法内部两级决策相同。

## Baselines

L0 使用查询私有页面目录，L1 合并同批相同页。两级都保留硬件缓存。SPANN 沿用 E050 主表物理列表号排序版本，引用其[封存时钟](../E050_serial-sharing/results/clock-spann-001/run.json)并重算指标，未重新标定 SPANN。

## Methodology

- 使用已核验的 E047 BANG 原生二进制，B160 直接测量三次。每次运行前 960 条查询并另采 160 条的 CUPTI 核时间。应用总价取三次完整标定的中位运行 repeat0。各次均拼接 E047 同一组末 64 条查询的实际 B64 标定，未插值。独立计时过程中前 960 条的原生召回略有漂移，见[记录](results/app-001/raw/repeats.csv)。与 E050 一样，计费按原生运行，页地址和质量按冻结轨迹。
- [在线目录](results/online-001/raw/summary.csv)每轮在 GPU 生成页请求、维护私有或共享哈希目录并给每个父节点分配落位。每种模式实测五遍，每批取中位，保留清零和发射时间。GPU FTL 独立编码所有页，提交和完成费用另计。逐轮原始排序计入回传后的工作。紧凑与详细后端重放全部七个批次。
- 全程 QPS 按 1,024 除以总秒数，平均按每批真实条数加权。完整批 QPS 单独按前 960 条的时间计算。有效 GB/s 为每批不同评分向量 ID 数乘 1,024 B 再除以总时间。供数占比为至少一个通道回传数据的时间并集占墙钟比例。短流仅用于本次对照。

## Reproduction

从仓库根目录加载 E047 环境。复算汇总不需要重新占用 GPU。完整复跑时按 native、app、online、sq、clock、full 的顺序使用[原始命令](analysis/runs.csv)和新编号，并同步更新依赖编号及汇总输入，保留原始记录。

```bash
source experiments/E047_h200-comparison/code/env.sh
.venv/bin/python -B experiments/E052_bang-b160/code/compare.py
```

## Results

| 方法 | 级别 | Recall@10 | 全程 QPS | 平均 ms | P99 ms | 有效 GB/s | 供数时间 | 完整批 QPS | 尾批 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BANG | L0 | 95.088% | 25,474 | 5.814 | 5.981 | 2.25 | 0.69% | 27,255 | 4.974 |
| SPANN | L0 | 95.068% | 26,191 | 5.824 | 6.396 | 837.34 | 41.41% | 26,627 | 3.044 |
| BANG | L1 | 95.088% | 24,553 | 6.041 | 6.221 | 2.16 | 0.60% | 26,206 | 5.073 |
| SPANN | L1 | 95.068% | 27,127 | 5.617 | 6.191 | 867.28 | 41.52% | 27,629 | 3.001 |

## Analysis

**固定批宽。** L0 前六批中 BANG 平均 5.870 ms，SPANN 6.009 ms。尾批 BANG 多用 1.931 ms，超过前六批累计省下的约 0.831 ms。按真实查询数加权的平均延迟和全程 QPS 对尾批的权重不同。L1 的 SPANN 在完整批和尾批均较快。

**计费。** BANG 有 855 轮。L1 少发 2,048 页，从 90,160 降至 88,112。由于 L0 硬件命中 2,025 页、L1 命中 13 页，实际只减少 36 次 sense。平均每批在线目录从 285.94 增至 504.76 µs，HBF 等待仅从 470.10 降至 466.82 µs。[计费敏感性](analysis/planner.csv)保留不计目录和额外强制同步的两档。

**波动。** 保持在线目录与 HBF 时间，代入三份原生校准，全程 L0 为 24,891–25,497，L1 为 24,011–24,574 QPS。完整批 L0 为 26,545–27,282，跨过 SPANN 的 26,627，L1 为 25,549–26,231，均低于 SPANN 的 27,629。范围仅反映本次三组应用计时，未覆盖 SPANN 跨时段波动。

## Conclusion

F406 在该固定轨迹上否决 H082。F407 表明共享页减少的感测不足以抵消 BANG 在线整理费用。此处同 B 比较不改变 E050 独立选优的排序。

## Verification

[全量双后端比对](results/full-001/raw/console.log)及[T188 独立复算](verification/review.md)。两级完整七批输出均逐字节相符。没有覆盖原有运行。

## Next steps

相同 B160 的比较引用此表，不足整批的尾部影响单列。若用于持续吞吐结论，需要更长的独立查询流和目标硬件标定。
