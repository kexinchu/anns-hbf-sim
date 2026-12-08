# 共享负载实验方法与证据边界

## 问题与比较对象
检验此前单查询约 4% 延迟收益在共享资源下是否保留。比较 Gorder/Porder 上的普通候选队列预取与 PQ8t 预测 frontier parent 后预取邻居；二者均保留原 HNSW 精确距离、搜索路径和输出。PQ 只影响预取，不用于裁剪候选或返回近邻。不是以 oracle 的未来 parent 驱动候选策略。

此前三个 agent 分别负责共享调度/缓存模型、原生 GPU 成本与独立事件审计、同预算账本与到达流/调优协议；主 agent 交叉核对并补齐源页生命周期、上层导航成本和最终负载验证。所有测量、模拟、调参、统计与绘图均在 cloudsys01；本地只读取或保存工件。

## 同资源预算
- 单个共享 16 MiB 增量池：原始页缓存、目录/元数据、PQ code/codebook、私有 LUT 与 ranking scratch。PQ code 共用一份 8,000,000 B，32 个 query 的 PQ scratch 共 294,912 B。
- 普通方法 3,958 个原始页缓存；PQ 方法 1,907 页。各方法在自己的缓存内调 pin/LRU 比例。pin 页按稳态预装处理，不收取每次查询加载成本。
- 同一份共同搜索/控制预算 13,216,000 B，包括 visited、候选堆、结果堆、当前 query、16 KiB 原始向量 staging、全局读请求状态，以及最多 4 MiB 的 deferred-free 原始页保留空间。共同预算加增量池合计 29,993,216 B；相同的图、上层常驻向量和页映射另加在二者之上。
- 最多 32 个活跃 query，超出者在外部入口队列等待；等待计入 response latency，尚未入场者不提前占 GPU 搜索状态。
- 256 banks，每 bank 2 个 buffer slots；16 channels，每 channel 32 credits、24 GB/s；4 KiB pages、sense 2.72 us；全局 speculative window 512。窗口是共享上限，不给每个 query 一份设备。
- 单个有限容量 GPU。主结果按 oldest-ready kind、最多 32 个已就绪同类任务即时合批；不为凑批等待，不把 batch 总延迟除以 batch size。敏感性实验用一条 persistent FIFO 执行通道。

## 被计入的干扰与生命周期
所有 query 共享 bank、channel、buffer、原始页 LRU 与在途合并表；缓存跨 query 保留。demand 优先，但已开始的 sense/传输不可抢占。发起 query 结束不取消已发出的错误预取。分类同时检查其他 query 是否使用页面，避免将跨 query 有效预取误算为浪费。

同一时间戳的到达/GPU 完成/零时延推进先汇合，再调度 HBF/GPU，避免事件插入顺序让较早处理的 query 的预取抢先于同时到达的 demand。这个一致的修正导致与旧逐 query 引擎极小的仲裁差异；不通过“只有一个 query 时切换算法”来强行匹配旧数值。

当前 wave 的原始页分配一直引用到 gather+staging+exact 完成。逻辑 LRU 可以先驱逐页面，但实际分配延迟释放并收费；新 query 不能把已驱逐的保留分配当作额外缓存命中。重读同一页生成新分配，旧引用仍有效。

每 query 的 foreign-spec bank/link blocking 是“到达时恰好被其他 query 的在服务预取阻塞”的时间区间并集；它不是完整的可相加因果归因。队列、credits、buffer 驱逐等全部进入实际事件调度，但没有全部拆成互斥延迟分量。

## GPU 成本与计算覆盖
GPU 原生 primitive 测量使用 cloudsys01 的 RTX A6000（物理内存为 GDDR6）；文中的 HBM 是逻辑部署预算，不是声称在 HBF/HBM 实机上运行完整引擎。最终成本文件为 shared_gpu_final_profile.json，SHA256:
1a83046a03990c3e171aae272420be57b9398aa444aae00ca4a5178edfc75b1d

精确阶段使用融合 source gather + staging write + exact distance 实测成本；dispatch B1 为 9.900 us、B32 为 12.618 us。每个正数任务执行固定 32 个向量槽位（包括 padding）；零任务跳过。persistent 敏感性使用按实际向量数测量的融合成本曲线。没有使用旧的免费 source copy 或纯 distance 成本。

上层 greedy navigation 从真实图与查询重放，加入每一步真实距离任务；平均约 10.2 个阶段、123 个距离/查询，最后入口与 L0 trace 核对。L0 初始距离不重复计算。

图邻接访问、visited/heap 控制和 CPU/GPU 控制逻辑仍理想化；GPU 成本来自 primitive fixtures，不是完整服务的端到端硬件实测。模型不确定性不包含在统计置信区间中。

## 调优、冻结与负载
先用 256 个 validation queries 调优；32-query 粗筛之后，候选在全 256 queries、两个到达种子上确认，以是否出现过载、然后跨种子平均 p99 为选择顺序。
普通预取搜索 queue {0,1,4,8}、window {8,32,128}；PQ 搜索 prequeue {0,1,4}、top {1,2}、同样 window；随后调 pin {0,.5,.75,.9}，并在验证集最佳两个 PQ 配置上补测 post/ready queue {0,1,4}，保留原 queue8。不是穷尽全部联合参数的全局最优保证。

最终在 Gorder/Porder、两种 GPU 实现模式上冻结三个负载锚点。测试其他负载按对数距离选最近的验证锚点，禁止用测试结果重新选配置。因此曲线允许在锚点分界处出现配置切换。

527 个 confirmation queries 没有参与本轮负载调优，但在此前单查询研究中用过；不能称为“全新未见查询集”。每个到达种子有一遍 warmup 和四遍 measurement，每遍独立打乱这 527 个查询；Poisson 到达，两种方法使用完全相同的查询顺序与到达时间。测试种子为 20261119、20261120。每次测试含 2,108 个 measured arrivals；这是固定经验查询混合的重复负载，不是 2,108 个独立新查询。

## 指标与饱和判断
QPS 是固定测量时间窗内的所有完成请求数除以窗口长度；p95/p99 包含所有 measured arrivals，并等待排空，包含入场等待。不能只统计窗口内完成的“幸运请求”。名义到达率与有限 Poisson 窗口的实际到达率分开保存。

过载证据：外部 pending 增长超过 max(8,2% offers)，且完成/到达比低于 .98；未见过载证据：增长不超过 max(4,.5% offers)，且比值至少 .99；其他为有限窗口不确定。这不是稳态的数学证明。报告 backlog、quartile latency drift 和窗口后的排空时间。

另用一直有请求可入场的固定 32-active closed loop 测吞吐平台；其 latency 从 admission 开始，只用来辅助容量判断，不能替代 open-loop response latency。资源占用使用测量窗口内的忙时交集；不能把含 warmup/drain 的全程计数除以测量窗口。
