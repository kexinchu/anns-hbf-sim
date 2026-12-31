# E006 — SPANN 原生距离比与前缀深度联合调优

## Objective
T012 检验 H007。原生 SPANN 已经按最近头的距离裁剪扫描范围，调优这个强基线后，[E002](../E002_adaptive-postings/README.md) 的冻结策略还能节省多少读页？

## Hypothesis & falsification
主判据采用对现有策略有利的事后网格下包络。对同一 p64 路由，在全部达 95% 测试覆盖的原生网格点中找物理页最少者。若冻结策略也达到 95% 且平均每查询物理页严格更少，则 H007 获支持；否则拒绝。另以 E002 的 10% 为有实际意义的次级节页门槛。用校准集独立选出一个可执行的原生点，在测试集单独报告；如果该点低于目标，不能作达标同质比较。

## Setup
基线为 c58dd196480cca6343c08d92487a59fa3953a584 及 [SPTAG 6529a77](https://github.com/microsoft/SPTAG/blob/6529a77c3875d325d55e6812f57ab5dd6116e49a/AnnService/src/Core/SPANN/SPANNIndex.cpp#L149-L183) 的 SearchIndex 截断逻辑。本地源文件第 162–168 行按最近头距离乘 MaxDistRatio，并在上限大于 0.1 时遇到首个超限头中止。SearchInternalResultNum 设定最多检查的头数。该版本的[参数定义](https://github.com/microsoft/SPTAG/blob/6529a77c3875d325d55e6812f57ab5dd6116e49a/AnnService/inc/Core/SPANN/ParameterDefinitionList.h#L105-L108)默认比值为 10,000，历史 GPU 适配器配置为 1.8。CPU 单线程、低调度优先级、无 GPU 测时。

## Dataset / workload
LAION 30M，512 维，平方 L2。原 256 条穷举头校准路由和 1,024 条 GPU p64 评估路由，每条评估查询保留两遍，4 条一批、1 批在途。原显存上限 7 GiB。使用每个 ID 最终真实所在列表和驻留头前十重建覆盖，使用原列表目录的 4 KiB 页和批内共享。沿用既有本地访问条件，指纹在运行清单中记录。

## Baselines
- 原生阈值从 1.000 至 2.000 步长 0.001，从 2.025 至 4.000 步长 0.025，从 4.1 至 10.0 步长 0.1，另含源码默认 10,000。每档配合最大深度 1 至 64。所有方法共享 p64 头路由，在决定读页前统一保留前十驻留头。
- E002 首轮的冻结 Poisson 页价策略 price_0.953，原参数与原路由。核对重新计算的在线决策和 E002 读页、命中结果。历史适配器的比值 1.8、深度 34 单列。

## Methodology
运行前登记 [网格](configs/grid.json)。64 个头按归档顺序使用从原查询和头向量重算的 FP32 距离。先在独立校准集找达到 95.3% 且总物理页最少者，平手依次选较高覆盖、较小深度、较小阈值。将选择写入运行文件，再在正式查询上评估网格和冻结点。前缀不能人为置零，空列表不发页。对原生校准点、原生事后最优、固定深度和 E002 冻结策略直接复算逐批页并核对网格。补充在原生事后网格中选择至少达到冻结策略实际覆盖的最省页点。按重复配对的 256 个批次重采样 2,000 次，固定比较点，区间不含选点不确定性。只报告覆盖和物理页，保持各路由结果固定，未测在线模型计算或 QPS。

## Reproduction
工作目录为仓库根目录。以下记录原命令。复跑须替换 grid-001 为新编号，保留既有运行。主执行程序由 code/run.py 调用，参数、退出码、环境和哈希见 [run.json](results/grid-001/run.json) 和 [输入指纹](results/grid-001/raw/manifest.json)。i7-12650H 单 CPU 线程，Python 3.12.3，NumPy 2.4.3。外层和子进程都请求了低调度优先级，系统最终优先级取决于 nice 叠加；本实验没有运行时间指标。

```sh
experiment=experiments/E006_tuned-pruning
manager=/home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py
python3 "$manager" run . E006 grid-001
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B "$experiment/code/run.py" grid-001
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B "$experiment/analysis/compare.py" grid-001
```

## Results
校准和正式评估的每个网格各含 1,142 个比值及 64 个最大深度，共 73,088 点。原始 [校准矩阵](results/grid-001/raw/calibration.npz)、[校准点](results/grid-001/raw/frozen-native.json)、[正式矩阵](results/grid-001/raw/heldout.npz) 与 [逐批决策](results/grid-001/raw/points.npz) 都随 grid-001 留存。[对照表](analysis/grid-001-table.csv) 和 [网格前沿](analysis/grid-001-envelope.csv) 可单独重算。

| 同一 p64 路由 | 比值 | 深度上限 | 正式覆盖 | 物理页/查询 | 批页数 P95 |
|---|---:|---:|---:|---:|---:|
| 历史基线 | 1.800 | 34 | 95.000% | 9,661.92 | 48,327 |
| 独立校准原生点 | 1.464 | 35 | 94.600% | 8,360.36 | 46,291 |
| 正式集事后最省页，门槛 95% | 1.418 | 40 | 95.000% | 8,735.44 | 50,093 |
| 正式集事后最省页，门槛取冻结策略覆盖 | 1.405 | 44 | 95.215% | 9,160.75 | 53,835 |
| 冻结策略 | 1.800 | 自适应，至多 64 | 95.215% | 7,568.48 | 47,359 |

F060 原生点的独立校准覆盖为 2,440/2,560，即 95.3125%。部署到归档 GPU 路由后覆盖降至 94.600%，未达标。F061 原生机制在正式集事后选出的最低 95% 成本为每查询 8,735.44 页。F062 在固定这些选择的条件下，冻结模型节省 13.36%，成对批次重采样区间为 11.36%–15.31%。相同覆盖门槛下节省 17.38%，区间为 15.51%–19.27%。

## Analysis
相对历史比值和深度，原生联合调优已把 95% 覆盖下的成本压低 9.59%。因此 E002 相对历史点的 21.67% 节省，换成更强的事后原生基线后收窄到 13.36%。冻结模型对 256 个重复配对批次中的 66 个会多读页，它和事后 95% 基线的覆盖差区间为 −0.117 至 +0.576 个百分点。两遍复用查询，条件区间没有纳入重新选择最省点、路由校准分布或跨数据集变动。
 
原生点的搜索阶段参数在此只改变读取截止位，所有方法都保留 64 头路由。比值大于 1.8 时可以选中本轮归档 GPU 原来未扫描的列表，覆盖借助真实的最终成员关系重建。网格下包络依赖测试集真值，线上无法直接使用这种选点过程。当前数据可支持同路由的算法代价比较，尚不能确定全参数空间的连续最优、原版 CPU SPANN 的吞吐，或 GPU 计算差异。

## Conclusion
H007 在预登记有限网格和这组查询上获支持，同时超过次级 10% 门槛。独立校准原生点的跨集失配表明部署前需重新验证召回。

## Verification
T013 由协调者独立复算两套完整网格和配对区间，限定范围 PASS。[报告](verification/review.md)

## Next steps
E007 将事后最优和同覆盖点接回实际 GPU，计入决策和打分开销。
