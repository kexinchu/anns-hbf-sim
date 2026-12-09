# Graph A/B/C：真实查询闭环首轮结果

**结论：三个组织已经在真实 LAION10M 上闭环运行并达到本轮质量门槛，但这轮不能排序 GPU + HBF 的最优组织，更不能推出 controller 必需。** 普通 GPU 缓存和同批请求共享已消掉大量读量；原型的 Python/CuPy 控制、排序和 gather 开销很大；同预算的 native resident compressed CAGRA 是必须优先比较的强基线。

## 完成范围与测量边界

正式套件 `formal-suite-v5` 共 18 个 jobs 全部 exit 0：A/B/C 各 128 查询 × 3 次重复，C width16 与 A exact-centroid 各 128 查询 × 1 次，A/B/C 各完整事件 trace32，以及 A/B/C/Cw16 各 Nsight profile32。重复块内使用 seed 20261124 打乱 A/B/C 顺序。整个套件 GPU0 独占，含 warmup、模拟、完整 trace、profiling/export 的 wall time 为 2488.38 秒；这不是查询时间。

全部使用原始 FP32 LAION10M、L2、同一 GT-v3、8 GiB 总预算、ready32、每次重复冷缓存，窗口间保留已填入的 GPU 元数据缓存。查询闭环是 q[4608:4736] 的 4 个窗口，训练参数冻结于 q[0:512]。每个正式 run 在训练 q[0:32] 完整 warmup 后重置 cache validity 和模型。GPU 实测设备是 **RTX A6000/GDDR6，非 HBM**。

下面的 GPU 时间是 CUDA-event **phase envelope**，包括原型控制/提交间隙；不等于 kernel busy time。L3/P3 是条件模型，链路设为 3 TB/s，P3 另含已声明但未校准的 sense/bank/buffer 参数。每一 GPU 阶段实际产生后继访问，返回数据可见后才继续计算；模型没有用 PCIe sleep 替代 HBF。功能性 H2D 和显式 D2H bridge 单列、未计入主时钟。串行窗口 barrier 实现尚不是最强异步流水线。

## 同一首轮查询的结果

GB 为十进制。A/B/C 数值为三次重复中位数；两个 control 只有一次。P3 read path 是各合法读 barrier 的模型等待之和，不能称为实测 HBF 时间。

| 组织 | GPU128 recall@10 | GPU phase envelope /128 | 实际交付 GB | P3 sense GB | P3 read path ms |
|---|---:|---:|---:|---:|---:|
| A：graph-routed region scan | .971875 | 10.277 s | 2.2770 | 2.3250 | 4.235 |
| B：region-local progress | .977344 | 75.713 s | 4.4809 | 6.8865 | 17.084 |
| C：frontier width4 | .974219 | 31.929 s | .5431 | 7.9240 | 26.625 |
| C：frontier width16 control | .974219 | 9.609 s | .5589 | 8.0035 | 15.240 |
| A：exact-centroid control | .971875 | 10.188 s | 2.2754 | 2.3234 | 4.223 |

B/C/Cw16 另有冻结参数的 **CPU4096 功能质量**：.977515、.974219、.974756；bootstrap 95% 区间分别为 [.975366,.979541]、[.971899,.976465]、[.972437,.976953]。三者 GPU128 的每个有序 top10 均与 CPU4096 对应切片一致，不能将 CPU4096 冒充 GPU4096 吞吐。A 有 GPU512 training recall .973438 和 GPU128 evaluation；没有补齐 A GPU4096 quality，不能假称所有组织在大评测集上已严格匹配质量。

主 run 的精确时钟身份 `model.now = sum(rounded GPU phase ps) + sum(read barrier ps)`、逻辑/交付 bytes、有效唯一返回 ID 和预算均已逐项检查；见 `formal-suite-v5/ANALYSIS.json`。全部18个 run 的最终距离也通过不导入 engine/Assets 的直接 FP64 L2 检查，最大绝对误差 2.647e-7；A 的正式 q4608/4609 使用真实 GPU route 在 CPU 复算有序 top10 完全一致。CPU/GPU共用算法语义的 NumPy/CuPy 后端，对应 ID 一致不等于完全独立算法证明；独立 scalar/path fixture 和数值检查另存，审阅入口见 `REVIEW_INPUTS.md`。

## 缓存、访问粒度与依赖应当分别看

| 组织 | cache/union 前请求 payload GB | 实际交付 GB | 每32查询窗口实际交付 GB（cold→warm） |
|---|---:|---:|---|
| A | 100.861 | 2.277 | 1.8208 / .2663 / .1295 / .0605 |
| B | 18.845 | 4.481 | 2.5565 / 1.0116 / .5741 / .3386 |
| C width4 | .634 | .543 | .1583 / .1351 / .1313 / .1185 |
| C width16 | .691 | .559 | .1654 / .1390 / .1342 / .1203 |

这是真实 GPU payload cache：初始无有效对象，miss 按相同 kind/ID 合并，数据可见后实际 scatter 填入 GPU，再标 valid 并实际 gather；这些 GPU 工作都计时。A 只分配 code cache，B/C 包含 adjacency。请求前 payload 不是实际 HBF 流量，各自 representation 和遍历顺序也不同。

A 每个 query 的约 95 个 read yields 是已知区域流的 tile admission。它只有 route→code stream 与 score→raw rerank 两组地址生产阶段，不能把 tile 数当作算法依赖深度。B 的完整 code+adj package 是同一已知地址请求，未人为拆两轮。B/C width4/C width16 的记录地址生产阶段平均约为 208.91 / 396.45 / 108.74；缓存可使这些阶段完全没有外部 miss，故也不等于 HBF 访问轮次或算法最小深度。地址时间戳记录保守生产边界，不证明最早可计算地址的所有运行时细节，更不证明“有足够 ready 请求却内部空闲”。

B 交付量明显高于 C，但 P3 sense bytes 更少；这是所选 packed layout、需求粒度、cache 和条件 bank 模型共同作用的现象。**不能把它直接升级为 HBF 特有冲突或不可消除残余。** 当前是对象级 demand fill，未耗尽完整页 drain 后填充相邻对象、raw 跨窗口缓存等兼容方案。8 GiB 下 compressed graph metadata 已能整体驻留，native resident baseline 也不能省略。

三个单独的 **cold trace32** 已通过不导入 simulator 的独立事件生命周期检查：请求可见/释放、bank sense 串行、两个 buffer 的引用/驱逐、core/link/local-write 服务约束及 receiver 容量全部满足。按逻辑 arena 归类的实际交付如下（MB，非主128的拆分）：

| trace32 | codes MB | adjacency MB | raw MB | P3 总 sense MB |
|---|---:|---:|---:|---:|
| A | 1812.954 | 0 | 8.389 | 1841.725 |
| B | 1277.893 | 1270.197 | 8.389 | 3934.523 |
| C | 141.880 | 8.013 | 8.389 | 2330.153 |

例如 C 的 code arena 有 538,274 次 sense，其中 291,783 次再次激活已 sense 过的页。这是本对象缓存策略/模型的可复查计数，**不是无法由 full-page fill 或驻留元数据消除的下界**，更不是实测 HBF bank 行为。

## 两个控制已经排除了过早归因

C width16 保留相同 GPU128 recall，交付量稍增，却把原型 phase envelope 从约 31.9 秒降到 9.6 秒，P3 read path 从 26.6 ms 降到 15.2 ms。这说明宽度/波次数仍可改变实现开销和条件路径，width4 绝不是不能消除的 GPU 或依赖极限。

A graph-route 与 exact-centroid 在全部 128 查询上返回有序 top10 完全相同，probe 集合平均重叠 .999118；两者此次时间也接近。因此本点没有图路由优于直接 centroid routing 的证据。A 应称 graph-routed scan hybrid，不能冒称原图遍历。

Nsight 诊断与对应未 profile 的首32窗口输出逐项核对，全部有序 ID 不变：

| profile32 | compute NVTX union s | 其中 kernel union s | 其中未记录 GPU activity s | CUDA-event相对未profile同窗口 |
|---|---:|---:|---:|---:|
| A | 3.402 | 1.009 | 2.386 | 1.282× |
| B | 25.803 | 2.497 | 23.176 | 1.279× |
| C width4 | 10.951 | .949 | 9.960 | 1.299× |
| C width16 | 3.321 | .294 | 3.015 | 1.325× |

完整结果保存于 `formal-suite-v5/*-profile-analysis.json` 和 `SUMMARY.json` 的 `profile_controls`。未记录 GPU activity 的区间不是“全部 CPU active 时间”，也不是可以无代价删除的 launch latency；表中已量出约28–32%的 profiling 扰动，不能直接拿 profile NVTX 时间替代主测量。原型使用的通用 sort/gather 和细粒度 Python 控制尚未被最强 native kernels 替换，不能从本表得出内生 GPU 瓶颈。

## 本轮允许与不允许的结论

本轮已获得可复现的真实查询数据流、同批共享/缓存、不同访问组织与宽度控制、逐阶段 GPU 测量及条件 HBF 路径，足以发现哪些推测不成立，也足以指导下一轮选择最小控制。

本轮尚不能选择论文主旨或最优架构：只测了 8 GiB/ready32，未完成资源二维网格；GPU实现尚非最强；HBF模型未硬件校准；普通 full-page cache/流水线控制未穷尽。**当前明确不支持以这些结果推进新 controller，或以某一原型输了来否定整个 GPU+HBM+HBF 研究问题。** native CAGRA/IVF-PQ/IVF-RaBitQ 的同预算、同 recall 对照由父实验统一汇总。

复现入口：`README.md`、`REVIEW_INPUTS.md`、冻结 `revisions/formal-v5/`、`formal-suite-v5/{jobs,orchestration,ANALYSIS}.json`。完整 trace32 的按类别物理 bytes 仅覆盖其自身32查询，不冒充主128查询的分项计数；主128总 bytes 是精确值。全部源数据 hash 见 `evidence/input-full-sha256.json`。
