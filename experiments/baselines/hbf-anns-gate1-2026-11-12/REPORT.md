# HBF–ANNS Gate 1：当前研究主张停止，完整门槛尚未完成

2026-11-12，America/New_York。

**决定：不进入 controller 设计。当前已执行的组合没有建立一种“已有方法无法解决”的显著残余。停止将重复读取、缺少页合并或固定候选的 bank 重排作为当前主贡献。** 这是对当前主张的停止决定，不是证明所有超 HBM ANNS 工作负载都没有机会。

**完整 Gate 1 状态：NOT CLEARED / INCOMPLETE。** 尚无真实超 HBM 工作负载和经过校准的 HBF 端到端执行。原生 GPU+NVMe 异步管线计时被外部 GPU 进程打断并作废；更高精度/默认快速模式补充被资源准入检查阻止，查询执行数为零。不能宣称已经复现并组合了所有最强方法。

## 1. 本轮新增执行，而非引用旧报告作结论

| 层级 | 实际执行 | 能证明的范围 |
|---|---|---|
| 原生 GPU | cuVS 26.10 C++ IVF-PQ64/128、IVF-RaBitQ4/7，nlist=1024，nprobe=16/64/256/1024，多个候选宽度 | 真实检索质量、实际表示与分配；不是 HBF 性能 |
| 兼容组合 | 383,844×128D 原始 FP32 patch 几何；PQ/PQR/RaBitQ、确定性 PQ 重构误差界筛选、静态/LRU 缓存、页合并与有限异步服务模型 | 同质量、显式容量账本下的逻辑页需求及模型服务时间 |
| 真实 NVMe | 原生 GPU 生成的固定 16 候选，O_DIRECT，串行/四 worker 异步/异步+256MiB 缓存，各三次 | 已有异步与缓存的实际读次数和局部回放成本；没有 GPU producer 重叠 |
| HBF 模型 | 实际候选页，64/256/1024 bank，5/12/20us sense，两槽，有限 credit、channel 排队、依赖下界 | 固定候选和固定模型的纯重排空间；不是物理 sense 或线上 P99 |

本地组合有 271 个候选/筛选/窗口配置及 105,600 行逐查询输出。它们是确定性配置枚举，**不是 105,600 次独立性能重复**。旧 32/32 查询被复用，属于探索筛查。16/24/32/40MiB 是容量敏感性包络，不是真实 GPU 的 HBM 上限。

## 2. 原生 LAION-2M：先改善表示，再讨论存储

输入：2,000,000×512D 归一化 FP32，原向量 4,096,000,000B。独立 tune 256、validation 256、test 1,024 查询。已有精确 GT 被复用；另对 tune query 0 作 CPU FP64 全库扫描，核对前十 ID 和距离一致。

按 tune 选择，test 不调参。下面 raw-page 数采用每 4KiB 两个原向量、无跨页布局。

| 质量目标 | 路径 | tune / validation / test Recall@10 | test 原向量页/查询 |
|---|---|---|---:|
| .95 | 7-bit RaBitQ 压缩域输出，nprobe=1024 | .96758 / .96523 / .96846 | **0** |
| .99 | 7-bit RaBitQ + 16 候选精排，nprobe=1024 | 1.000 / 1.000 / 1.000 | **16** |

7-bit 索引序列化为 947,153,961B，选中 test 配置搜索后设备总占用约 1.318GiB；RMM 当前约 .883GiB。整个运行累计 RMM peak 约 2.812GiB，不能用索引文件大小冒充运行峰值。

**这里原向量本身也放得进 48GiB RTX A6000。** 因此这些结果支持“当前数据不能建立 HBF 检索必要性”，不能外推为超 HBM 结论。.95 下消除了原向量读取这一动机，但还没有通过线上 SLO 证明一个完整部署。

搜索时使用 LUT16。原生 top-512 并不保证排序，本轮显式按返回距离排序后才取候选前缀；未排序的首轮诊断废弃。top-512 时间不冒充直接 top-10 时间，不据此宣称最快 GPU 基线。

官方源码还支持 9-bit 与 QUANT4/QUANT8；已准备补充执行器，但外部 GPU 占用超过准入阈值，未启动该轮 CUDA 工作。**.99 下需要 16 页是本次已测精度范围的结果，不是不可消除下界。** 更丰富表示、OPQ/图索引、RaBitQ-SSD 或 Lychee 都可能进一步改变前沿。

## 3. 本地完整兼容组合：压缩吃掉主要页需求

质量：mean tie-aware Recall@10≥.95，且至少 90% 查询 recall≥.90；同一 IVF 路由、原 FP32 数据、非跨页布局。账本包含公共 ID/map、码本/编码、8MiB 工作区；筛选另收每向量一个向上取整 FP32 重构误差半径；缓存每页收 4096B payload +64B metadata。

静态 cache 的 calibration 使用 leave-one-query-out，evaluation 只使用 calibration 训练的频率。LRU 每个 split 冷启动。避免让缓存对自己的训练请求命中后参与不公平选参。

| 逻辑总容量 | calibration 选中的既有组合 | evaluation recall | cache 后逻辑冷页/查询 |
|---:|---|---:|---:|
| 16MiB | PQ8、R192、LRU | .96250 | 104.6875 |
| 24MiB | PQ32、R24、训练静态 cache | .990625 | 15.5000 |
| 32MiB | RaBitQ3 distance-only、R16、LRU | .990625 | 10.5625 |
| 40MiB | PQ64 压缩域输出 | .95000 | **0** |

对照 PQ8 不加缓存为 110.21875 页。这里主要变化来自更好的表示和较小的质量合格候选集合，**不能把页数比当成加速比**。

加入普通确定性 triangle-inequality 筛选后，任何被保留的精排答案都与同候选集合的完整精排一致。筛选 CPU/元数据处理时间被乐观地设为零，但按有界准入窗口执行的额外 I/O 依赖轮次仍收费。该筛选没有成为全局 calibration 选中的最优页需求或模型 I/O 方案；不把这一种标量误差界的失败推广为所有筛选方法无效。

## 4. 实际读取：普通机制已经覆盖重复页

固定 1,024 条 test 查询×16 候选，每查询恰好 16 页；整个 test 共 16,384 次页需求、16,093 个唯一页。

| NVMe 回放策略 | 三次中位完成时间 | 实际 4KiB 读 | cache 命中 |
|---|---:|---:|---:|
| 串行，1 worker | 1.41885s | 16,384 | 0 |
| 有界异步，4 worker | .55398s | 16,384 | 0 |
| 异步 +256MiB host cache | .60104s | 16,094 | 290 |

这些是**固定候选 NVMe 回放**，不是 GPU+HBF 搜索 QPS。GPU 生成阶段不在回放时间内。三个策略的精排结果 mean recall 均为 1.0；进程读字节与显式 4096×read count 匹配，逐查询时间和结果 ID 已核查。cache 负收益只描述三次运行，不证明缓存普遍拖慢搜索。

即使免费提前看到完整 test，完美去重最多省 291/16,384=**1.7761%** 页。实际普通 cache 已经省 290 页，仅比全 test 唯一页数多 1 次读。当前管线没有 cross-worker single-flight；该遗漏在这条 trace 上至多还留 **1 次**重复读，而不是一个显著新机制机会。

这个结论只约束相同候选和布局的去重。cache 放在 host DRAM，元数据分配没有单独峰值测量；不把它冒充 HBM cache 的全系统预算或能量结果。

## 5. 剩余 bank 服务：多数是必需 sense，主参数纯调度空间极小

使用同一实际 16 候选页，所有最终地址就绪后开始。主模型 256 bank、16 channel、12us sense、24GB/s/channel、两槽、32 credit/channel。加入两个有效依赖下界：任何输出都不早于首次 sense 完成；任一 bank 的最后一页必须在其串行 sense 链后输出。

| batch | 普通异步平均模型服务 | 平均依赖下界 | 所有批次中，任意纯重排相对本策略的加速上限 |
|---:|---:|---:|---:|
| 1 | 17.0536us | 17.0534us | ≤1.0071× |
| 16 | 57.9393us | 57.9207us | ≤1.0036× |
| 128 | 220.6707us | 220.6707us | ≤1.0000× |

这只对相同候选、物理映射、冷状态和整批完成目标成立。下界不使用免费减少候选或改变页映射。**主参数下关闭“更聪明 bank 重排”立题。**

参数扫描并非处处没有间隙：充足 credit 的角点中，相对下界的最大比值约 1.1573。这是松下界留下的上界空间，不是已实现收益，也没有证明已有流量整形/传输调度无法解决。更低 credit 还会制造普通并发不足，不能算新发现。源模型不包含真实热、功率、ECC/维护和 GPU 反馈，不能据此关闭这些边界。

## 6. 哪些成本仍然存在，哪些可以立题

| 剩余成本 | 当前证据 | 研究判断 |
|---|---|---|
| coarse routing、压缩扫描、selection | native 执行存在；1024 probes 实际扫描全库 | 未证明需要这么多工作；快速模式/更好索引尚未排除 |
| .99 下完整向量精排 | 已测 4/7-bit 范围剩 16 页 | 不是必需下界；9-bit 未执行，不可据此立题 |
| compulsory page sense 与页内浪费 | 模型中存在 | 物理成本不等于可通过新系统移除的成本 |
| 重复页/未合并请求 | cache 后仅多于唯一页下界 1 次 | 停止作为主贡献 |
| 固定候选 bank 重排 | 主模型距下界不足 1% | 停止；角点保留为模型诊断 |
| GPU-I/O 反馈、真实低延迟服务 | 原生并发计时因外部 GPU 任务作废 | 证据缺口，不能称新残余 |
| 真正超 HBM 的压缩索引/后缀读取 | 当前 corpus 不满足 | 未验证，不能人工缩小容量制造 |

当前没有一项达到“显著、可移除、且最强兼容既有方法仍解决不了”三项同时成立。

继续 controller/OSDI 主线的条件只有：指定一个**真实超可用容量**、质量与 SLO 固定的负载；先执行原生强表示/索引和普通缓存、流水线；然后取得合法在线信息到达和物理工作之间的明显残余。当前结果不授权扩大 controller 设计，也不建议继续优化已关闭的配对、去重和固定候选 bank 排序。

## 7. 证据与复现

- 协议：[PROTOCOL.md](PROTOCOL.md)；修正与作废记录：[EXECUTION_NOTES.md](EXECUTION_NOTES.md)。
- 本地原始结果：[local_per_query.csv](local_per_query.csv)、[local_selections.json](local_selections.json)。
- 原生 GPU：[gpu_results.json](gpu_results.json)、[gpu_configurations.csv](gpu_configurations.csv)。
- NVMe 原始证据：[remote-evidence/nvme_replay.json](remote-evidence/nvme_replay.json)，同目录包含九次逐查询 CSV、输出 ID 与日志。
- 模型：[gpu_candidate_io_model.json](gpu_candidate_io_model.json)。
- 独立核查：[verification.json](verification.json)；完整内容哈希：[manifest.json](manifest.json)。
- remote：`cloudsys01:/home/kec23008/hbf-anns-gate1-20261112`，索引和完整候选文件保留；未修改原数据、旧实验或外部进程。

本地：`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 local_gate.py`，然后 `python3 model_audit.py`、`python3 verify_results.py`。CPU 源输入路径固定在脚本中。remote 原生 GPU 和 NVMe 分别由 `gpu_gate.py`、`nvme_replay.py` 驱动。`pipeline_gate.py` 的被打断 GPU 并发结果无效；`gpu_quality_extension.py` 是尚未通过资源准入的补充，不列入测量结果。

相关能力边界：[GPU IVF-RaBitQ](https://arxiv.org/html/2602.23999)、[RaBitQ-SSD](https://arxiv.org/html/2610.02652)、[Lychee](https://arxiv.org/html/2610.30697)。后两者没有在本轮完整复现；不能把标量 PQ 误差界称为它们的替代复现。
