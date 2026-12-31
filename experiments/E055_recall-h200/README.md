# E055 · LAION-30M 固定 BS=4 的 Recall@10 与模拟 QPS

**当前独立调批版** [主图 PDF](figures/recall-qps.pdf) · [PNG](figures/recall-qps.png) · [E057 方法和数据](../E057_tuned-recall/README.md) · [高召回放大图](../E057_tuned-recall/figures/detail.pdf)

下文保留 E055 的 BS=4、批内共享对照。2026-12-28 按用户指定路径发布 E057 主图。旧版主图已另存，以下链接均指向原版。

[BS=4 原图 PDF](figures/recall-qps-b4.pdf) · [完整横轴](figures/all.pdf) · [高召回放大图](figures/detail.pdf) · [116 个工作点](analysis/points.csv) · [95% 门槛](analysis/at95.csv) · [复核报告](verification/review.md)

**固定每批 4 条、1 批在途，实得 Recall@10 ≥95% 时，测试配置中 SPANN 吞吐最高，为 4,959 QPS。** 同一批宽下，IVF–RaBitQ 达到 3,338 QPS。FusionANNS 停排版读的页更少，但多轮控制开销抵消了收益。RUMMY-style 与 CAGRA-style 的差距约 1.4%，不足以判断稳定排序。

![实验图](figures/recall-qps-b4.png)

## Objective

在同一 H200 级 GPU 与 SG3 HBF 模型上改变六种方法的搜索参数，测量真实检索答案的召回率与对应的模拟吞吐。使用所给参考图的指标和对数纵轴。主图放大 70%–99%，覆盖 111 个配置。另有[全范围 PNG](figures/all.png)和[94% 以上 PNG](figures/detail.png)。5 个低召回 CAGRA 配置保留在全图和 CSV 中。

## Hypothesis & falsification

[H085](configs/protocol.md) 要求每种适配器至少有三个不同召回值且至少一档达到 95%。83 个主配置已满足。另保留 BANG 的 15 个 PQ224 配置与 CAGRA [补测的 18 个迭代上限](configs/dense.md)。同一参数组内按参数顺序连线，未用插值或拟合补点。

## Setup

单卡服务显存上限 7 GiB，计入接收区和 SQ/CQ。E047 H200 级应用模型、SG3 只读 16×192 GB/s、4 KiB、2 µs 感测、3 TB/s 接收。W1，批内共享，串行支付应用、发令、读页和精排费用。关闭读刷新和软件跨批预取。GPU 标定使用本机 RTX 4060 Laptop 独占锁，CPU 模拟时间与宿主磁盘 I/O 不计入 QPS。[标定与时钟说明](analysis/pricing.md)

## Dataset / workload

LAION-30M，512 维 FP16，平方 L2，同一组 1,024 个留出查询，全库精确真值。分母为 10,240。每档单遍闭环。没有开放到达、外部排队与组批时间，未按平均响应门槛筛掉配置。

## Baselines

[SPANN、RUMMY-style](analysis/lists.md) 扫头数和探测数，[IVF–RaBitQ、FusionANNS 停排](analysis/ivf.md) 扫 nprobe，BANG 扫 PQ 字节数和搜索宽度，[CAGRA-style](analysis/cagra.md) 扫迭代上限。前五种重用已核验的检索决策，重新计算应用费并逐轮重放 HBF。CAGRA 在原始全库图上独立检索并补做 CUDA 阶段标定。这些结果针对仓库适配器，不能作为原版系统的实机排名。

## Methodology

所有点均逐查询核对返回 ID。所有配置合计重放 903,345,797 页。QPS = 1,024 / 虚拟总秒数。95% 门槛按未舍入命中数 ≥9,728 判断，每种方法选达标的最高模拟吞吐。未强行匹配各点的精确召回。显存、端到端时间分项、P99、应用计费 ±20% 敏感性和原始记录路径见[全点表](analysis/points.csv)。

## Results

| 方法 | 配置数 | 达标最高吞吐的设置 | 命中数 | Recall@10 | 模拟 QPS | 批均值 ms |
|---|---:|---|---:|---:|---:|---:|
| SPANN | 23 | 34 头 | 9,728 | 95.0000% | 4,959 | 0.807 |
| IVF–RaBitQ | 9 | nprobe 350 | 9,758 | 95.2930% | 3,338 | 1.198 |
| FusionANNS 停排 | 9 | nprobe 350 | 9,758 | 95.2930% | 2,470 | 1.620 |
| RUMMY-style | 8 | nprobe 300 | 9,745 | 95.1660% | 2,361 | 1.694 |
| CAGRA-style | 32 | 42 轮 | 9,743 | 95.1465% | 2,329 | 1.717 |
| BANG | 35 | PQ128，L77 | 9,737 | 95.0879% | 925 | 4.325 |

## Analysis

[仅主网格](analysis/thresholds_primary.csv)中 CAGRA 在 48 轮达到 95.8301% 和 2,057 QPS。[含补测点](analysis/thresholds_all.csv)时，第 40 轮为 9,723 个命中，差 5 个才达到 95%。第 42 轮通过，得到上表结果。其他五种方法在这一门槛下的入选点不变。阈值表还覆盖 80%、85%、90%、92%、96%、97%、98%，未达到的组合不提供推断值。

## Conclusion

H085 在固定工作负载与模型下得到支持。结果支持按实际召回选择可行配置。该实验未测各方法独立调批后的最高吞吐，也未证明持续服务的尾延迟或刷新代价。G3 HOLD。

## Verification

独立核验 [PASS](verification/review.md)。[五个 E050 对照](analysis/anchors.csv)的逐批时钟输出与本次重放逐字节一致。两次列表导出一致，原始 CAGRA 与镜像检索的初始化及前 24 轮访问和答案也一致。

## Reproduction

在仓库根目录运行下列只读复核。所有 27 项运行的命令、状态、源码副本、时间与输出校验值见[运行索引](analysis/runs.csv)及各自 run.json。重放须另分配运行名与输出目录，保留已有记录。脚本在本机索引、E046/47/50 归档和当前版本的 SG3 时钟上执行。

```sh
E=experiments/E055_recall-h200
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B "$E/verification/verify.py"
```

[失效记录和下一步](handoff.md)
