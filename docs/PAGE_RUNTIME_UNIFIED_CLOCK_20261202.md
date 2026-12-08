# 分页模拟器运行开销与统一服务时钟

## 验收边界

本轮分别验证两件事：旧协议下优化只减少宿主机执行开销；新协议下 GPU 消费与内存事件有明确的因果时钟。两者不能混作同一项加速。

旧协议的基线是 SIFT1M 8 查询留下的 2,074 批次外部页面请求。保持原始页面顺序、8 frame、到达屏障、配置和模拟完成时间；比较累计有序 HBF DeviceTrace 与 HBM burst 摘要。摘要相同是强回归证据，不是所有输入的形式化等价证明。

## 瓶颈与实现

128 批次函数级剖析发现约 25,830,936 次 `ReadPath::response` 和 22,179,441 次 `ReadPath::candidate` 查询。大量调用发生在请求尚未就绪时，每次 pump 都重新检查。第一版仅维护 pending/ready 目录，完整重放只从 99.28 秒降到 95.26 秒，不足以解决问题。

第二版增加读取完成通知和按原 transaction ID 排序的响应目录；休眠读取只在其等待条件唤醒或完成时重新检查。通知同步更新目录，不插入新模拟事件，不改变媒体/链路时序、仲裁策略或原有提交顺序。已就绪读取与写入仍按原 ID 合并。

`ANNS_PAGE_INDEX=OFF` 保留扫描路径；`CHECK` 用原状态逐项核对目录、完成通知和可交付响应；`ON` 去除检查开销。修改通过版本库 overlay 应用，不改动固定版本 vendor 源码。

完整重放的第二轮实测：OFF **100.9401s**，ON **68.9355s**，减少 **31.71%**（工具执行速度约 **1.464×**）。2,074 个原始完成时间及累计有序事件摘要全部相同。初始化单列，计时不包括初始化；这是一组共享主机顺序对照，不提供统计置信区间。改善仍未消除模拟执行开销，不声称硬件被加速。

CHECK 模式32批次差分通过。相关 CTest 18/18通过，其中响应资源的3项读取历史归档，不能冒充当前新代码的端到端运行；其余包括协议/恢复/多通道/reset/缓存及新页面时钟验收。第一次执行的3项缺文件失败保留，补齐原归档后重跑，没有放宽断言。页面时钟另有10个非法协议序列；离线时钟参考有5个字段篡改负例。

## 新时钟：cuda-envelope-v1-max

旧页面协议继续可用。新协议需显式 `--cuda-envelope-v1`：

1. `FETCH` 经完整 EventLab HostDriver/DeviceDriver 链路完成 HBF 读取，再完成 HBM frame 写入。
2. 客户端上传实际 sidecar 页面，在同一 CUDA Graph 中捕获两个显式 external event 节点和消费 kernel，测量消费区间。该区间包含真实 A6000 GDDR6 访问和设备侧事件/调度开销，不是纯算术时间。Python 提交间隙在区间外。
3. `CONSUME duration_ps` 在同一模拟时钟上启动 HBM frame 读取和 CUDA 区间。消费结束为 `max(HBM_read_end, CUDA_end)`。
4. 完成后才能 FETCH 下一批；非法次序、未消费退出和非法时长被拒绝。

完全重叠是显式模型假设，避免把含 GDDR6 访存的 CUDA 区间与同一数据的 HBM 读取直接相加。另记录串行相加作为敏感性场景；它不是已证明的真实硬件上界。

模型仍排除 CPU 图控制、元数据生成与上传、PCIe staging 和结果返回。HBM 按整页读取计费，尚未还原 GPU warp 的精确内存请求；refresh 仍关闭。它是有因果约束的服务时间模型，**不是校准过的端到端硬件延迟，不能换算硬件 ANNS QPS**。

实际向量/邻接字节来自客户端 sidecar，EventLab 检查符号内容 token；GPU 正确性检查不能证明真实链路上的逐位数据传输。8 × 4KiB frame 也不是整个搜索状态和 CUDA 临时分配的显存预算。

实际墙钟包含 Python、IPC、模拟器运行、CUDA、拷贝、日志和主机调度。它只衡量验证工具执行效率。不得与原生 CAGRA QPS 或模拟服务时间直接相除。

计时负对照：在主机提交开始/结束 event 之间插入 30ms sleep，普通事件计时得到 30.133ms，显式捕获节点为 0.017536ms；两者均验证 kernel 的数值输出。捕获无 sleep 为 0.011264ms。这验证提交间隙被排除，不证明时间戳开销为零或等同 HBM 硬件。CuPy 安装版未暴露 record flag，使用 CUDA 公开 ABI `cudaEventRecordWithFlags(..., cudaEventRecordExternal)`，常量与语义核对安装版官方头文件。普通捕获 event 的失败尝试与此前受提交间隙污染的未完成运行均保留，不计入正式结果。

## 扩大验证的冻结条件

使用已保存的官方 CAGRA 单图，SHA256 `5d002351ca0a847036319cafa4c150a827f79e16c1b957528b71d9fbba906fd1`，不重新构图。自定义 beam64、每步扩4点、最多64轮，k=10；这不是原生 CAGRA 搜索 kernel。

64 个官方查询的 ID 为 `floor(i*10000/64)`，包含原来的8个查询。独立 CPU 整数全库距离检查官方 GT 的 top-10 距离边界，允许并列。CPU 与 GPU 每步比较 frontier、新候选、beam 和距离；遍历策略共享，因此属于数值/分页执行差分，不是独立搜索算法证明。真实页面内容破坏用于验证该差分能拒绝错误。

SIFT 分量是 0–255 的整数，128 维平方距离最大为 8,323,200，小于 FP32 连续整数的精确表示范围；因此本例可以要求 GPU 距离与 CPU 整数结果逐值一致。不能把这一判据直接推广到任意浮点向量。

设备使用空闲 A6000 GPU 1；启动前复查 UUID 和其他进程，不停止他人任务。共享 CPU/内存没有隔离，不声称稳定峰值性能。

## 64 查询验收结果

- 正式运行退出码0，64/64逐步轨迹一致；官方 GT 距离边界全库复核通过。
- Recall@10 = **0.9859375（631/640）**：55个查询为1.0，9个为0.9。通过本轮整体0.95门槛，不代表全部10,000查询已验收。
- 122,288次页面读取，16,573批次。离线参考检查全部连续时间边界、HBM与CUDA完成约束通过。
- 实际查询墙钟 **583.696s**，均值 **9.120s/查询**，范围4.385–11.348s；初始化17.635s另计。等待服务进程561.266s，占 **96.16%**；实际页面拷贝6.416s。
- 模型服务时间总计 **368.560ms**，均值 **5.759ms/查询**；其中 CUDA event 区间累计277.671ms。串行情景为383.925ms。以上均不是校准后的硬件端到端延迟，不计算硬件QPS。
- `--corrupt` 实际修改 sidecar 向量，在query0产生明确 `CPU/GPU graph divergence`，退出码1，负向验收通过。不是依赖导入失败或超时通过。
- 空 CUDA 捕获事件区间实测3.072–4.224us；本轮未扣除它。它提示设备侧事件/调度成本不可忽略，也进一步限制了将消费区间解释为纯计算的可能性。

96.16%的占比高于旧试跑87.86%，不等于优化退化：两轮查询数、CUDA实现和消息协议不同，非等待部分也显著改变。**因果速度对照只采用相同旧协议下2,074批次的100.94→68.94秒**，不将两个端到端试跑直接相减归因。

优化后128批次剖析（已扣初始化，带插桩，不能与无插桩墙钟混算）显示：`execute_media` 自耗时2.126s，`queue_responses` 0.384s，`device_pump` 0.228s，`try_cache` 0.164s。仍有185,996次媒体执行/仲裁入口。原来的重复候选/响应轮询已削减，但媒体就绪判定与仲裁仍是主要残余；**瓶颈尚未完全清除**，不得用吞并事件或降低链路粒度冒充等语义加速。

证据保存在 `gpu/evidence/page-runtime-unified-20261202/`：完整归档含原始页面请求、事件摘要、逐查询输出、时钟轨迹、剖析、负例、失败尝试、源码及输入/二进制哈希。未重新拟合媒体参数；硬件校准仍未通过。

## 复现入口

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DANNS_PAGE_INDEX=ON
cmake --build build -j8
python3 tests/page_clock_contract.py build/graph_page_server
python3 tests/unified_trace_contract.py
# OFF 与 CHECK 分别另建目录，保留二进制，再重放已归档的原始 wire.jsonl。
python3 tests/replay_page_trace.py --trace frames-8-wire.jsonl --out new-diff-dir /path/server-off /path/server-on
CUDA_VISIBLE_DEVICES=<free-GPU-UUID> python gpu/cuda_graph_clock_contract.py
CUDA_VISIBLE_DEVICES=<free-GPU-UUID> python gpu/cagra_unified_sift.py --server build/graph_page_server --dataset /path/to/sift --graph /path/to/frozen/graph.npy --out new-results-dir --queries 64
python3 tests/unified_trace_contract.py new-results-dir/wire.jsonl
```

CUDA 路径需要本次使用的 CuPy/CUDA 环境及 Linux CUDA runtime；新输出目录必须不存在。测试程序不会停止其他 GPU 任务。`--corrupt --queries 1` 应以明确的 CPU/GPU 图轨迹不一致失败，不能把导入或设备错误当作负向测试通过。

本次为 GCC11.4、Release `-O3 -DNDEBUG`、Python3.12.13、CuPy14.0.1、NumPy2.2.6。证据目录的 `environment.txt` 和 `SHA256SUMS` 记录环境与归档校验；`incomplete-archive.tgz` 是首次打包缺版本说明文件的残留，不作为正式证据，正式包为 `evidence.tgz`。
