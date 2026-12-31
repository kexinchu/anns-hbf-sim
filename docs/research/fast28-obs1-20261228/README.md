# T213 · 第一个观察的图表与数据核对

## V3.1 · 已由 T214 同步到主稿

[中英审阅 PDF](v3/review.pdf) · [双栏预览](v3/preview.pdf) · [逐句理由](v3/changes.md) · [独立审阅](v3/review.md) · [LaTeX](v3/observation.tex) · [完整补丁](v3/proposal.patch)

作者已选择持续供数为主线。五种适配在各自达到 95% 召回门槛的最快已测合格点，HBF 回传数据时间均不足一半。SPANN 最高为 41.23%，三种方法至多 1.45%。一条 RUMMY 与 SPANN 的对照补充每条查询所需的数据量。[合并后主稿](../../../paper/main.pdf)直接导入作者原图，保留 example.tex。引言的存储对照占用表 1，供数时间表自动编号为表 2。

后续修改从 [paper/main.tex](../../../paper/main.tex) 及其引用文件开始。以下命令记录合并前检查，当前复核见 [T214](../fast28-sync-20261228/README.md)。原先 V2 的试排记录仅用于追溯。

```sh
D=docs/research/fast28-obs1-20261228
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$D/check.py"
git apply --check "$D/v3/proposal.patch"
sha256sum -c "$D/v3/paper-before.sha256"
(cd "$D/v3" && sha256sum -c SHA256SUMS)
```

## V2 · 历史试排

[图表试排 PDF](preview.pdf) · [五个工作点](metrics.csv) · [复核脚本](check.py) · [仅供试排的差异](placement.patch)

这是插图和数据的排版试验。作者提供的 [PDF](../../../paper/figures/recall-qps/recall-qps.pdf) 和 [example.tex](../../../paper/figures/recall-qps/example.tex) 原样使用。试排副本中，图及五行数据表放在 §2.1 末尾，紧接 T199.08、位于 §2.2 之前。第 1 页右栏可同时容纳两者。正文从 1 页变为 2 页，参考文献从第 2 页移至第 3 页。供数时间和有效带宽的定义、串行适配条件及观察的正文还需随论证确认后写入。试排图注沿用已有示例，尚未作为新段落完成评审。未改 paper/，未合并 T201。

## 图表依据

1. **选哪个点**　仅在作者图示的五种适配中，对每种选实测 Recall@10 至少 95% 的最高合格模拟 QPS。核对 [82 个图中配置](../../../paper/figures/recall-qps/data.csv)、[完整网格](../../../experiments/E057_tuned-recall/analysis/grid.csv)和 [E057 选优](../../../experiments/E057_tuned-recall/analysis/at95.csv)。SPANN 34 头命中 9,728/10,240，正好达到阈值。35 头为上一版对照。
2. **有多少时间在回传**　按[项目口径](../../../experiments/E050_serial-sharing/README.md)取至少一个 HBF 通道回传响应数据的时间并集，除以整个模拟时长。即使任一通道在传都计入，最高也只有 41.23%。该指标与有未完成请求的时间、平均通道占用、设备忙碌时间有别。其余时段可能有感测、排队或 GPU 计算。
3. **传出多少有效数据才能完成查询**　每批中实际评分的原始向量按 ID 去重，每个计 1,024 B。所有批次的有效字节之和除以端到端总秒数得到有效带宽，除以 1,024 条查询得到每查询平均有效数据量。单位为十进制 GB/s 和 MB。排除邻接、短码与长码、重复传输及填充。该指标与引言中算入整页的传输带宽不同。RUMMY 与 SPANN 的平均有效数据量为 281.83 和 31.31 MB/查询。用未舍入值计算，RUMMY 的有效带宽为 SPANN 的 88.8%，每查询的有效数据量为 9.00 倍，吞吐为 9.87%。同为每批 160 条的 SPANN 与 BANG，前者有效带宽为后者的 372.3 倍，QPS 高 4.83%。

### 边界

同一组 1,024 条查询，7 GiB，按查询数加权的平均批次服务时间 ≤10 ms，含尾批。BANG 固定批宽 160，其他方法每个搜索设置独立选批宽。采用 H200 级与 SG3 HBF 模拟，一次一批，查询间不合并请求，读与算串行，无刷新。该设置区别于引言中合并同页请求的 B128 实验。RUMMY 仅保留分组方式，FusionANNS 仅移植停止规则。固定硬件配置下的结果支持讨论供数间隔及每查询数据量，无法单独量化提高 HBF 峰值带宽的因果收益，也无法验证服务尾延迟。

## 复核和接续

从仓库根目录执行以下命令。SPANN 用目录和向量 ID 文件逐批核对，另用同一过程交叉复算 35 头历史记录。其余四项逐字节核对 E057 和 E050/E052 重放结果。无新性能实验，未改任何原始运行。

```sh
D=docs/research/fast28-obs1-20261228
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$D/check.py"
git apply --check "$D/placement.patch"
sha256sum -c "$D/paper-before.sha256"
```

D1 在 main.tex 加载 graphicx，D2 将导入的示例与图片加入 Makefile 依赖。D3 仅在 background.tex 两小节之间插入作者原图与数据表。对照标签如下。

| 试排表头 | 含义 |
|---|---|
| Highest simulated QPS at Recall@10 ≥ 95% | Recall@10 至少达到 95% 的各方法最高模拟吞吐 |
| Method / Batch / QPS | 方法、批宽、每秒完成的查询数 |
| Effective bandwidth (GB/s) | 有效带宽，单位为 GB/s |
| HBF transfer time (%) | HBF 供数时间占端到端总时长的百分比 |

已在隔离副本构建正文和独立证据页，未见未定义引用、越栏告警或字体缺失。下一步先确认上述论证顺序，再做中英逐句正文、独立审稿与作者确认。应用前重读论文和图，复查作者增量。

## V2 试排独审

独审只覆盖 D1–D3 的数值和位置，未将尚待撰写的观察记为通过。原稿没有此表，未给原表打分。试排的新颖性呈现不适用，技术可靠性 9、清晰度 8、准确性 9、一致性 9、可读性 9。五行数值与批宽复核一致，阈值明确，定义暂在本页。图与表同栏且保留原图。正式入稿时需补可引用的表题或将表并入同一图，明确比较口径。
