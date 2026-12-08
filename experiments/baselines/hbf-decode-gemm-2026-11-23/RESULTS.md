# 三条静态路径：解码一次、跨查询 GEMM 强基线

2026-11-23。结论：**补上该基线后，仍存在高外部带宽下的条件性计算—读取交换空间；尚不能宣称 HBF 实机端到端净收益，或所有更强压缩实现都无法覆盖。没有设计调度器。**

## 测量范围和公平性

- 实际运行：cloudsys02.engr.uconn.edu，RTX A6000 GPU 1，UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`。每次实验都有 guard：开始前检查其他 CUDA 客户端，运行中每 0.5 秒检查；最终计时和时间线 guard 均成功且没有发现其他客户端。该检查不提供 CPU 隔离，也不能排除采样间隙内的极短活动。
- Text2Image10M，10,000,000 × 200，4096 条相同查询及 GT；复用已有探索查询池，并非新留出集。仅这个维度/数据集/逻辑 batch 的结论。
- 共同质量门槛：平均 recall@10 ≥ 99%，至少 98% 查询的 recall@10 ≥ 90%。这是同质量要求，**不是完全相同的实测召回或结果集合**。
- 共同预算：**2 GiB 托管服务分配上限**，包括索引、scratch、staging；不包括 CUDA context/library 的不可归属分配。不是进程总显存 ≤ 2 GiB。离线索引加载、构建、host 数据准备不计搜索耗时；首次临时全驻留对象在计时前释放。
- 原生 RaBitQ 使用 RMM 1984 MiB 上限；decoded 使用 CuPy 1984 MiB + API RMM pool 64 MiB；raw 使用 CuPy 1600 MiB + Faiss scratch 256 MiB。允许低于上限，不要求用满。decoded streamed 峰值 CuPy live 1.255 GiB，额外 API scratch 4 MiB；resident 1.799 GiB，额外 scratch 0.5 MiB；raw CuPy live 0.742 GiB，另有 Faiss scratch。native 日志 RMM peak 2,019,261,187 bytes。context-inclusive resident 设备占用约 2.29 GB，因此不能把这里改写成进程总显存公平性结论。
- 所有完整搜索时间归一到 2048 queries；每次先暖机一遍，再对 4096 queries 跑三遍。不是在线 p99 或到达过程吞吐测试。native 16 × B128；decoded streamed B2048；decoded resident 8 × B256；raw B2048。
- raw coarse index 与 RaBitQ coarse index 来自不同构建路径，probe 分别为 256 和 512。比较的是质量达标的完整静态路径，不是固定同一 routing 后只切换一个算子的因果实验。

## 三条路径具体是什么

1. **Native**：作者 GPU IVF-RaBitQ，6-bit，probe512，QUANT4 查询编码，已有代表点阈值/原子更新实现，内存池与 device-property cache，R32 FP32 原向量重排。此次完成干净复测；上一轮属性缓存计时受并发污染的数据不参与比较。
2. **Decoded**：读取完整 6-bit 码；每个 list 的每条向量每个逻辑 batch 解码一次；同 list 的查询共享展开数据，进行 CUTLASS FP16 Tensor Core GEMM、FP32 累加，官方 cuVS warp-distributed top32，滚动全局合并，再 R32 FP32 原向量重排。固定 128-list 一组，不跨 batch 保留展开数据。
3. **Raw**：读取 FP16 原向量，固定 256-list 一组，跨 query CUTLASS FP16 GEMM、FP32 累加、官方 cuVS top10、全局合并。每个 batch 完整传入 4 GB；保留 IVF 路由，没有改成全库精确搜索。FP16 相对原 FP32 参考不保证相同 top10，但实测达标且质量略高于另两条路径。

Decoded 已做的补强：不逐 query 解码；不在每个 query–vector score 上重复算缩放和偏置；不使用逐 query GEMV；使用 Tensor Core；固定 CSR query–list pairs；一次 host 规划批量任务；复用展开/score 工作区；同时测试码常驻与码流式读取；去除无效空 list pack blocks 的变体也测了。

对于原始完整码估计 `d = fadd + ||q-c||² + fscale(q·z)`，提前形成

`x' = [2c - fscale*z, -(fadd + ||c||²), 0, ...]`，`q' = [q, 1, 0, ...]`。

则 `q'·x' = -d + ||q||²`，同 query 内排名等价（FP16 舍入另作实测）。原旋转维度 224，扩到 256；因子、中心和偏置按向量处理一次。独立 CPU 标量解码检查 97 条真实向量；GPU score 与实际 FP16 展开值的 CPU 计算误差约 5e-7。召回对全部 4096 条查询检查。

## 实际结果

单位 ms / 2048 queries。内核时间来自单独 Nsight Systems 采集的前 2048 条查询；完整搜索来自不带 profiler 的全 4096 查询三遍均值。两者不是可逐项精确相减的同一次运行。

|静态路径|平均 R@10|R@10 ≥ .9 查询比例|完整搜索|GPU 内核总时间|主要外部向量/码 payload|
|---|---:|---:|---:|---:|---:|
|Native RaBitQ + R32|99.1821%|98.3398%|205.06|163.37|52.43 MB raw；码常驻|
|Decoded streamed + GEMM + R32|99.2456%|98.3887%|223.51|109.54|1.68 GB code + 52.43 MB raw|
|Raw FP16 + GEMM|99.2700%|99.0967%|203.15|31.34|4.00 GB raw|

**当前 PCIe 上 raw 与 native 的约 1% 差距不支持稳定净收益结论。** native 有 CPU gather；其开销随 host 状态变化。GPU 并发 guard 不等于 CPU 资源隔离。decoded 三个完整 pass 分别 223.31/223.93/223.29 ms；raw 为 203.10/202.97/203.39 ms。

其他控制：

- 码常驻、B2048 的 g16/g8 在本预算下 OOM；这是该配置不可行，不是量化算法本身不可行。
- 改 B256、g32 后码常驻成功且召回相同，折合 2048 queries 为 669.88 ms；较小子批重复展开、任务准备、selection，所测配置不如 streamed。没有声称穷尽常驻模式的所有分块方案。
- streamed probe256 平均召回约 97.793%，不达标，不能用它的较短时间比较。
- 额外 compact-pack 变体：内核 108.74 ms，producer 扣 code transfer 后 130.75 ms，与主结果 130.35 ms 接近；完整搜索 237.90 ms，主要多在 host gather（30.35 vs 17.09 ms）。不将这一较差完整时间当成 raw 优势；条件性比较可采用它更短的内核时间。

## GPU 时间到底花在哪里

来自 Nsight Systems 的同一条 profiled batch，单位 ms。内核时间包括访存等待，不是纯算术执行时间；不能再把估计的显存传输时间加到它上面：

|GPU 内核类别|Decoded|Raw|
|---|---:|---:|
|解码并折叠仿射项|19.02|0|
|query packing|14.14|1.93|
|GEMM|45.08|16.47|
|list 内 top-k|22.94（top32）|10.03（top10）|
|其余：初始化、路由、合并、重排等|8.37|2.91|
|合计|109.54|31.34|

Native 的 bitwise/筛选主 kernel 156.28 ms，占其内核总时间约 95.7%。解码 GEMM 已显著消减这项成本，不能再以旧 bitwise 路径作为唯一强基线。

剩余差距也**不只是解码的 19 ms**：质量达标配置下 decoded probe512 对比 raw probe256；旋转/扩维后 GEMM 维度为 256 对比 200；中间候选 top32 对比最终 top10；query packing 和 score 处理都更多。这是一条“表示误差 → 为保召回增加搜索工作 → GPU 成本”的路径级现象，不应归因成 HBF 粒度或某个单独解码算子。

CUDA event 的阶段区间包括 host 提交空隙；不能把 event 的 prepare 28 ms 都叫 GPU 算术。Raw 的完整搜索减向量 H2D 为 44.19 ms，而其内核为 31.34 ms，保留了约 13 ms 的提交/准备等差额。Decoded producer 减 code H2D 为 130.35 ms，内核约 110 ms；rerank 阶段另外有 host gather 17.09 ms、raw H2D event 5.40 ms。它们来自不同测量口径，勿直接组成严格时间守恒等式。

## 显存流量与外部读取：不能混为一项

Nsight Compute 三条路径都返回 `ERR_NVGPUCTRPERM`，没有取得任何实际 DRAM bytes counter。原始失败 CSV 已保存。**以下是逻辑张量字节，不是 GPU DRAM 实测；缓存复用、tile 重读、非合并访问和写回会改变实际流量。**

|每 2048 queries 的逻辑动作|Decoded streamed|Raw FP16|
|---|---:|---:|
|从外部取得主要连续数据|1.68 GB code|4.00 GB raw|
|解码后写入 GPU 工作区|5.12 GB|无解码展开|
|GEMM score 写入|9.732 GB|4.750 GB|
|top-k 读取 score 的逻辑规模|约 9.732 GB|约 4.750 GB|
|packed query 写入|约 0.537 GB|约 0.210 GB|
|末端 raw rerank payload|52.43 MB|无独立 rerank|

Decoded 的外部压缩不意味着较小的内部数据流：在该配置中，仅展开写加 score 写/读已达约 24.58 GB；raw score 写/读约 9.50 GB。这里没有计入 GEMM 对向量/查询的实际缓存重用和重复读取，不能用该表声称某一路已被 DRAM 带宽限制。

离散 R32 raw gather：FP32 每向量 800 B，计入跨页，按逻辑 B2048 内唯一 4 KiB 页乐观合并，native 约 308.65 MB，decoded 约 308.59 MB。它们不是 host→GPU payload 的 52.43 MB；native 实际 B128 子批若不能跨子批复用，页读取会更多。此页数为布局计算，未实际从 SSD/HBF 冷读。

本轮外部供给是 host DRAM→PCIe→GPU，raw 向量 H2D 158.96 ms（约 25.16 GB/s）。不是 SSD 或 HBF 测量。读码事件均值 70.24 ms。CUDA DMA 传输统计不是 kernel DRAM counter，不能补上后者的缺口。

## 高带宽下是否仍有净收益空间

只对当前静态串行 raw 路径做带宽替换：

`T_raw(B) = 44.191 ms + 4 GB / B`。

`B` 必须是数据实际送到 GPU 的有效带宽，不是 HBF 标称 channel 总带宽；保留当前 raw 的非向量传输开销，不引入重叠或调度收益。

|假设有效外部带宽|Raw 条件性时间 / 2048 queries|
|---:|---:|
|25 GB/s|204.19 ms|
|50 GB/s|124.19 ms|
|100 GB/s|84.19 ms|
|200 GB/s|64.19 ms|
|1000 GB/s|48.19 ms|
|3000 GB/s|45.52 ms|

给压缩路径极有利的对照：将其**所有外部读取、CPU gather、主机控制等都免费**，只保留当前测得的 GPU 内核时间。native 为 163.37 ms；decoded 取 compact 变体更小的 108.74 ms。Raw 保留自己的 44.19 ms 非向量传输开销，在约 **62 GB/s** 以上仍短于这一 decoded 参考；100 GB/s 时为 84.19 vs 108.74 ms。

这说明 **“只要按 list 解码一次再 GEMM，raw 读取就一定没有空间”不受这次实验支持**。但 108.74 ms 是当前实现的测量参考，不是算法下界；约 62 GB/s 是敏感性计算，不是已校准的硬件交点。

尤其不能忽略：

1. A6000 仍实际受 PCIe 限制，不能通过把公式中的 B 改成 3 TB/s 就得到实测系统。HBF sense、bank 分布、buffer、供给队列和接口还没校准。
2. 外部 DMA 与 GPU 工作区流量可能共享 GPU 内存资源；“加快输入而保持 kernel 时间不变”的假设需要验证。
3. GEMM–selection 融合、不同码宽/重排宽度/分块、跨 batch 展开缓存等未被穷尽。融合可减少表中的 score 物化；不能把本次物化成本称为不可避免。
4. 两条路径的路由和达标 probe 不同；还不能把全部差距归因给压缩表示本身。
5. 只测 D200、大 batch、复用的查询池，没有高维/小 batch/p99 外推证据；也没有完整 prior-art 排除证明。

**决策：保留“质量达标下，原向量读取替代压缩路径额外 GPU 工作”的候选；不进入调度器设计，不宣布 OSDI/VLDB 机制或 HBF 实测收益。** 已经验证的是三条具体静态实现的 GPU 服务需求和读取需求差异。实际 DRAM 流量与真实 HBF 供给仍未验证，所以用户要求的“不可被覆盖的净收益”尚未完全成立。

## 工件和复现

- `summary.json` / `summarize.py`：从原始 JSON/CSV 重算表格、条件性交点并断言最终 guard 成功。
- `evidence/*_results.json`、`*_answers.npy`、`rq_clean/test32_b6/*`：完整搜索计时、逐 query 结果、native R32 候选。
- `evidence/{raw,decoded,compact,quant}_nsys.nsys-rep` 和 `*_stats_*.csv`：真实 CUDA 内核及 DMA 时间线。profile 结果不替代未插桩 wall time。
- `evidence/*_ncu.csv`：计数器权限不足的原始证据；没有伪造或推算成实测的 DRAM 数据。
- `evidence/*_guard.json`、`gpu_monitor.jsonl`：GPU 并发检查与失败运行记录。任务结束已停止自己的 monitor，不影响他人任务。
- `evidence/sha256_manifest.json`：源码、编译库、native driver 与查询文件哈希；构建命令 JSON 和作者原码读取文件同目录保存。大型数据/index 及已有环境依赖仍在远程路径，归档不是完全自包含镜像。
- 运行 `python3 summarize.py` 可在无 GPU 的本地重算数值。`logical_gemm_flops` 等 raw 历史字段只记录最后 group，不可作为全 batch 总量；本报告 score bytes 使用全局 `useful_flops / (2*200) * 4` 重算。
