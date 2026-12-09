# Prefetch 文件级整理结论

范围为全部 `hbf-related-pages-a6000-*`，target 保持 `experiments/prefetch/<原顶层目录>/<原相对路径>`。2023 目录实为空；12-03 是主要演进，12-04/concurrent-v7 是独立修正实验，不能按日期或重名去重。冻结源码即使字节重复也逐文件保留出处。

本轮只有文件盘点、原文审阅、哈希、Python 语法解析及归档成员目录读取；没有修改/移动/删除源，没有 Git 操作，没有新 GPU 实验，也没有重新验收历史报告中的正确性/性能声明。manifest status 均应结合这一边界理解；历史 ACCEPTED/FINAL_ACCEPTANCE 不等于本轮复验。

## 演进与证据选择

|阶段|应保留的意义与默认结果限制|
|---|---|
|v1、根 pilot、followup|形状成本与 CPU 搜索/条件模型分开。v1 同步密集选择不是强实现；followup 补全 frontier 成本，取代仅 score+top10 的完整计算估计。负收益有证据价值。|
|native-v2、attribution-v3|GPU 原生分页实现与选页成本归因；不是官方 CAGRA。v3 单页/整轮取消揭示正负混合因果效应；插桩 wall 不作新端到端时间。|
|optimized-v4、retry-v4|优化基线及重试证据；retry 配置 [512,0,3] 阶段相减出现负残差，report-valid.py 排除全部96条而非只删坏点；剩余结果保留，不能把整轮统称无效。新增 trace 未完整回收。|
|pagecap-v5|单页/小组限制改变导航，未过调参 recall 的配置不是合格性能点；固定轨迹回放是条件诊断。串行 centroid 版本独立保留，不混正式均值。|
|graphnext-v6 → concurrent-v7|v6 逐组串行化污染性能，v7 修复并用 v4 逐波与答案 gate。v6 源码与功能审计保留，但其旧性能不再作为强基线；v7 固定规则仍 k0 最快，是有效负结果。|
|eventlab-v8 → simulator-v9|v8 过渡适配源码保留；v9 使用 HBXim/HBM 完成时钟与实测 GPU 服务闭环，不能把模拟器运行 wall 当硬件响应。|
|merge-v10、batch8-v11|v10 同轮精确 merge/窗口控制，初版 radix 小集合退化独立归档；v11 B8 同时到达共享设备，逐查询响应不除8。v9/10/11 是后续执行基线来源，不等于当前物理校准通过。|
|policy-v12、fused-policy-v13|选页/预算与等语义融合。v13 交错配对仍比不预取慢2.6%；未经配对的表观提升不能作为成功结论。|
|nonblocking-v14、piggyback-v15|非阻塞和 ready-only 搭批改善实现但未超不预取；pool/trace 诊断只在既有状态评价，不能推导新策略响应。|
|trigger-v16|进展门控与旧前沿父节点预测仍无稳定净收益。serial-selection-diagnostic 是停止的部分运行，正式版本改并行选择。|
|fresh-trigger-v17、fused-notify-v18|新精确评分触发，transport-only 与早评分区分；v17 DMA 通知草案不混最终 mapped 版。v18 融合和空通知抑制值得保留，但不预设仲裁改动有净收益。|
|critical-path-v19、pressure-normal-first-v20|v19 只重建原 trace 关键等待/压力实例；v20 完整执行检验 normal-first，零动作条件作计时负对照，不能把作业减少当净收益。|
|selection-causality-v21、page-paths-10k-v21|前者因果快照候选池诊断，后者10k真实 GPU 逻辑路径、无10k HBF 时序和精确GT。结构规律/节点覆盖不等于端到端加速或 ANN recall。|
|node-frontier-v22|固定训练/校准/验证树与部分top8，排名信号覆盖更多下一轮展开节点；没有在线新策略。q5000..5031 旧 beam128 后在v23被查明 recall94.375%，不可作为95%门槛性能比较。|
|fused-top8-v23|共享 beam256 后 recall97.1875%；固定 top8/64页预算，完整响应没有净收益。保留 quality-beam128 失败点及 serial/linear 原型，但默认实现是 top8_fused.cuh。|
|top8-review、tree-bound|review 是既有证据复核，unexecuted-draft 从未编译执行。tree-bound 冻结 v22 树，在 v23 beam256 基线按已完成评分因果触发；零预测成本/无限理想供给/全部需求瞬时是不同松弛，不能宣称在线性能或普遍数学上界。初次 smoke 字节守恒失败只在归档内保留，修正版才用于报告。|

## 优先保留及排除口径

优先 Git 候选是所有冻结源码、配置、协议、REPORT/RESULTS/CONCLUSIONS/IMPLEMENTATION_REVIEW、来源和哈希清单、精简 summary/acceptance/resource 审计、必要小型逐查询结果。负结果不删除；archive-invalid 表示历史/不进默认结果，不等于抹去源码或无研究价值。部分混合文件同时含有效和失败配置，保留整体并在本表明确限制，不伪造按配置拆分文件。

所有压缩归档、原始日志、原始 ledger/waves/trace、索引/数组/模型、冻结二进制以及 >=10MiB 文件列 external-artifact；只记录实际源路径、大小、SHA256 和建议 artifact_target，未实际搬运。原始日志不进 Git，必要解释由报告和审计JSON保留。空完成标记等可再生产物列 exclude-generated。build/vendor/.git/cache 目录与符号链接在 exclusions.json 列出，未跟随链接；空目录不伪造文件行。

同一源码/数据的重复副本不自动去重；总集成可在 artifact 存储层用哈希核对，但须保留每个实验出处。归档内已有大量原始记录，archive-members.json 是容器索引，不把未解压的成员伪称本地独立文件或逐成员已哈希。

## 语义与性能边界

A6000 实测的是 GDDR6 上的 CUDA 服务/部分主机控制；HBF/HBM 时序仍是模型。不同版本的 CPU 功能搜索、延迟注入、在线 co-simulation、离线 snapshot、固定决策乐观回放不能并表当同一种性能。B8 response 是每查询 finish-arrival，既非 batch/8，也非稳态吞吐。早评分改变搜索路径，transport-only 保持需求和合并语义；同 recall、同页/帧预算以及相同 backend 应按各协议核对，不能从版本号推断。

依赖和阻塞见 DEPENDENCIES.md：主要为冻结 HBXim/EventLab/Faiss 闭包、原始图/向量/新查询、远端 tmpfs 与 retry-v4 未回收 trace。v11 对象已本地确认与 v23 输入哈希相同，这是部分闭包证据，不是全环境一致性的证明。

## 文件数量与大小（实际核查）

|action|文件数|bytes|
|---|---:|---:|
|archive-invalid|62|859,576|
|exclude-generated|30|0|
|external-artifact|1411|13,768,556,631|
|keep-code|485|4,036,958|
|keep-evidence|679|30,654,244|

合计 **2667 个实际普通文件，13,804,107,409 bytes（12.856 GiB）**。直接保留代码/证据共1164文件、34,691,202 bytes；另62个历史无效/诊断文件859,576 bytes需单独展示。1411个外部工件约12.823 GiB，未复制。

exclusions.json 共43项：空目录1、缓存目录13、符号链接29；后者不解引用、不计入普通文件总数。已解析220个 Python 文件且零语法错误；11个压缩包成员目录读取成功，未检查归档成员内容hash。逐文件存在/大小、唯一source和target映射再次检查通过。源文件SHA256在盘点流式读取时计算；不把旧manifest中的hash直接当新hash。
