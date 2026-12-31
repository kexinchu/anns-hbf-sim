# E057 · LAION-30M 各方法独立选择批宽的 Recall@10–QPS 曲线

[指定路径 PDF](../E055_recall-h200/figures/recall-qps.pdf) · [原始 PDF](figures/recall-qps.pdf) · [高召回放大](figures/detail.pdf) · [完整横轴](figures/all.pdf) · [95% 结果](analysis/at95.csv) · [原五项对照](analysis/anchors.csv) · [960 组候选](analysis/grid.csv) · [独立核验](verification/review.md)

**在本次模型和批宽网格内，Recall@10 ≥95% 时 CAGRA-style 以 BS=88 达到 34,963 模拟 QPS。SPANN 在 BS=160 达到 26,706 QPS。BANG 全部固定 BS=160，达到 25,474 QPS。** 五组指定参数都复现了原记录。SPANN 从 35 个头减到 34 个头时，恰好达到 95%，因此按门槛选出的结果高于截图中的 26,191 QPS。

![按搜索设置独立选择批宽的六方法曲线](figures/recall-qps.png)

[可编辑绘图脚本](../../paper/figures/recall-qps/plot.py) · [绘图数据](../../paper/figures/recall-qps/data.csv) · [单栏、双栏与原版使用说明](../../paper/figures/recall-qps/README.md) · [完整绘图包](../../paper/figures/recall-qps.zip)

## Objective

应用户要求重测 [E055](../E055_recall-h200/README.md) 的 116 个检索配置。BANG 使用指定的批宽 160。其余五种方法在每个固定搜索参数下分别选择吞吐最高的可行批宽。原图的固定 BS=4 和批内共享都发生了变化，不能把两版图的差额全归因于批宽。

## Hypothesis & falsification

[H087 预登记](configs/protocol.md) 要求复现 E050、E052 的五个原配置，且六种方法各有至少三个可行的实得召回值并能达到 95%。若答案不同、计时不闭合或任一条件不满足，结论需重审。任何方法都无需在原来的参数上取得最高吞吐。

## Setup

H200 级应用计价和 SG3 HBF 只读回放。16 通道，每通道 192 GB/s，4 KiB 页，2 µs 感测，接收上限 3 TB/s。7 GiB 包含接收区和 SQ/CQ。每次仅一批在途，应用、队列提交、读页、完成和后续计算串行付费。L0 将查询的页面分开管理，软件不跨查询共享页面。关闭跨批预取和读刷新。

## Dataset / workload

LAION-30M，512 维 FP16，平方 L2。沿用同一组 1,024 条留出查询和全库精确真值，按 10,240 个近邻 ID 计分。重新核对实际检索答案，按批宽重建每轮请求并重新运行时钟。复用已归档的检索路径、搜索参数和部分应用标定。本机 RTX 4060 Laptop 补测了 CAGRA 阶段和 IVF 短码形状。吞吐为模型估算，未在实体 H200 与 HBF 上做端到端测试。

## Baselines

| 方法 | 测试 BS | 搜索配置数 | 组合数 | 显存超限 | 均值超限 | 可行 |
|---|---|---:|---:|---:|---:|---:|
| [BANG](analysis/bang.md) | 160 | 35 | 35 | 0 | 2 | 33 |
| [SPANN](analysis/lists.md) | 16、32、64、96、112、128、144、160、256，另有补测 | 23 | 225 | 49 | 0 | 176 |
| [IVF–RaBitQ](analysis/ivf.md) | 4、8、16、32、64、96、112、120、128、256 | 9 | 90 | 1 | 20 | 69 |
| [FusionANNS 停排](analysis/ivf.md) | 同 IVF | 9 | 90 | 1 | 24 | 65 |
| [RUMMY-style](analysis/lists.md) | 4、8、16、32、64 | 8 | 40 | 0 | 13 | 27 |
| [CAGRA-style](analysis/cagra.md) | 4、8、16、24、32、48、64、80、88、96、104、112、120、128、160 | 32 | 480 | 157 | 0 | 323 |
| 合计 | | 116 | 960 | 208 | 59 | 693 |

SPANN 的 64、68、96 头另测 BS=48、72、80、84、85、88，详见[容量边界](configs/boundary.md)。CAGRA 采用[私有页目录和批形状标定](configs/cagra.md)。FusionANNS 移植的是停止规则。各适配器均有实现和计价差异，结果限定于上述条件。

## Methodology

先剔除显存超限的 208 组。其余 752 组分别执行一次确定性回放，共 5,590,859,534 次逻辑读页。QPS 等于 1,024 除以模拟总秒数。每条查询的响应时间取所在批的服务时间，按查询数对各批加权，包含不足一批的尾批。筛选使用未舍入的均值 ≤10 ms。无开放到达、外部排队或等待组批。P99 用同一组 1,024 个延迟值的线性分位数。

每个搜索配置保留可行的最高 QPS，完全相同则优先小批宽。BANG 的两个 L=192 配置均超时，余下 [114 个工作点](analysis/points.csv)中有 [98 个前沿点](analysis/frontier.csv)。若同方法另一点在召回和吞吐上均不差且有一项更好，原点用空心符号。折线只连接实测过检索质量并完成回放的前沿点，未通过插值得出任何门槛结果。主图展示 70%–99% 的 109 个点，另五个低召回 CAGRA 档见[全图](figures/all.pdf)。

## Results

[逐门槛选优](analysis/thresholds.csv)取实得召回至少达到目标的最高吞吐。下表要求至少 9,728 个命中。

| 方法 | 参数 | BS | 命中数 | Recall@10 | 模拟 QPS | 查询加权均值 ms |
|---|---|---:|---:|---:|---:|---:|
| CAGRA-style | 42 轮 | 88 | 9,743 | 95.146% | 34,963 | 2.446 |
| SPANN | 34 头 | 160 | 9,728 | 95.000% | 26,706 | 5.709 |
| BANG | PQ128，L=77 | 160 | 9,737 | 95.088% | 25,474 | 5.814 |
| IVF–RaBitQ | nprobe 350 | 120 | 9,758 | 95.293% | 11,879 | 9.783 |
| FusionANNS 停排 | nprobe 350 | 96 | 9,758 | 95.293% | 10,703 | 8.774 |
| RUMMY-style | nprobe 300 | 16 | 9,745 | 95.166% | 2,635 | 6.072 |

## Analysis

- SPANN 的 35 头、BS=160 复现 95.068%、26,191 QPS 和 5.824 ms。34 头少命中 7 个，少读 249,495 页，仍达到门槛。BANG 的相应对照直接来自 E052 的 BS=160，未用 BS=448。
- CAGRA-style 在 42 轮时，BS=88 使用 6.429 GiB，BS=96 超过上限约 14.4 MiB。前者用 12 批完成检索。批宽越大，每批的固定计算和控制费用可以由更多查询分担，接收区也越大。该适配器使用合成驻留微基准估计 GPU 阶段费用，未完整计量生产系统的数据整理与调度。
- [完整批次复核及费用敏感性](analysis/sensitivity.csv)中，IVF 的 BS=120 包含一个 64 条尾批。仅完整批次的均值为 10.046 ms。如果再要求完整批次均值 ≤10 ms，改选 BS=112、11,619 QPS。其余五种在 95% 门槛下的入选点保持不变。将全部应用费用降低 20% 后，BANG 和 SPANN 的顺序反转。该试算固定设备和队列费用，不能当作置信区间。
- IVF 两种方法每档有 3–5 条查询的部分冷页归属不唯一。在其余查询归属固定的条件下，每档最多漏计 125 个重复冷页，约占 0.031%，不改变已核对的答案。大探测数的内存池限制和串行拆分见[原始说明](analysis/ivf.md)。

## Conclusion

H087 在本次工作负载上成立。结果只表示给定批宽网格和同一批查询上的选择。BANG 未搜索其他批宽。应用费用依赖投影，不能据此推断原版实现的硬件排名、线上排队表现或刷新代价。G3 仍为 HOLD，未改论文。

## Verification

[独立核验](verification/review.md)按查询答案、真实批大小和逐轮时钟重算。[34 项对照](analysis/controls.csv)的打包页序、时钟输入和输出均与旧记录逐字节一致，包括[五个指定配置](analysis/anchors.csv)。[原版 BS=4 图](../E055_recall-h200/figures/recall-qps-b4.pdf)保留在 E055。

## Reproduction

在项目根目录运行只读复核。完整命令、输入摘要、失败记录和原始文件路径见[运行索引](analysis/runs.csv)、各运行的 run.json 和[交接说明](handoff.md)。

```sh
.venv/bin/python -B experiments/E057_tuned-recall/verification/verify.py
```
