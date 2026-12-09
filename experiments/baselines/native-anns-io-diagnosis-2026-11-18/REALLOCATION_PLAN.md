# 普通兼容基线：缓存与异步读槽预算重分配

状态：仅准备独立驱动并完成静态语法/代码检查；未运行 GPU、真实 I/O 或数值实验。没有修改 native_service.py、native_io.cpp/.so、raw_uring.hpp 或既有 driver。深度32是上一轮实验上限，不是NVMe硬件上限。

`run_reallocate.py` 复用现有 Engine/NativeIO，固定 backend4（注册文件和缓冲区）、完整8-byte索引、top-R20k、整数精排、8个预分配host slot和8个Python I/O caller上限。

|总读槽|每盘读槽|现有read buffer|LRU预算|两者预算合计|实际native线程|
|---:|---:|---:|---:|---:|---:|
|32|16|32MiB|1024MiB|1056MiB|2|
|64|32|64MiB|992MiB|1056MiB|2|
|128|64|128MiB|928MiB|1056MiB|2|

C API的workers参数必须不小于inflight，因此传入32/64/128。这是构造上限，不是实际CPU线程数；backend4始终仅创建每盘一个ring线程。独立ledger和native资源查询分别记录声明与实际资源，warmup后核验两条命名ring线程。固定缓冲区注册复用以上payload，不额外复制。

这是相同**cache+read-buffer分项预算**。ring映射、注册元数据、队列/Context元数据和allocator开销不在该分项内；ring映射另计，未知内核元数据仍写null。随着深度增加，SQ/CQ映射、注册页/元数据和队列上限会增加，不能声称总kernel/host字节精确相等。host staging/GPU预留相同。每次先完整关闭旧native context，再创建新context，避免两套缓存/注册buffer重叠。

screen为depth32/64/128 × active4/8 × gap2/8/32共18组配置，再完整反序，共36个64-query cohort，固定q0–63。gap2/8对应extent64页，gap32对应extent256页。所有资源配置保持缓存与buffer合计1056MiB。新目录名包含depth、cache、active、gap、extent及repeat，计划/manifest/source snapshot/完整result均保留。

confirm默认对指定depth/active/gap运行1024-query cohort（q2000–3023），并包含同active/same-gap的depth32控制和旧depth32/active4/gap8 anchor；去除完全相同的重复配置后，以正序和反序各运行一遍。`--single-confirm`只生成指定配置的一轮确认，用于主流程另行安排对照；不能将孤立确认点当完整因果对照。

只输出计划，不导入GPU服务：

```sh
python run_reallocate.py --tag reallocate_v1 --phase screen --plan-only
python run_reallocate.py --tag reallocate_confirm_v1 --phase confirm --inflight 128 --active 8 --gap 2 --plan-only
```

主流程获准启动后移除`--plan-only`，并沿用设备监控与独立结果审核。驱动默认细采样开启，可用`--no-profile`明确关闭；必须跨对照统一。warmup、context setup和注册计入工件但在warm serving计时之外。每次cohort结束同时核验旧受保护sources和新driver哈希。

结果解释要求：保留所有慢态与失败；比较候选/page hashes及最终ID/距离，确认同语义；报告read bytes、cache hits、native resource ledger、CPU、延迟、device状态，不能只选择最大QPS。跨状态不能把差异归为更深队列收益。screen是筛选，不是容量/稳定性证明；确认仍应与同active/same-gap depth32及旧anchor对照。gap增大同时改变字节和请求数，必须分别呈现。若128仍上升，只能说测试范围仍未饱和，不能宣称到达物理上限。

当前静态审核：现有native允许inflight≤workers≤128；backend4实际线程数2。每盘最大64个固定buffer/槽，buf_index和ring本地slot映射无须修改。每个query事件容量由候选数限制而非深度限制，最多2R页，现有slot容量足够。运行时会明确断言注册数量及既有buffer字节；尚无depth64/128执行结果。
