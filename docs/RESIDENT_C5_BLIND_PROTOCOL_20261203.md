# C5：物理在途限制、CTA 争用和缓存干扰的盲测准备

历史预运行状态（后续GPU验证见 [C5结果](RESIDENT_C5_VALIDATION_20261203.md)）：协议已冻结，CPU 差分通过，10个 GPU 内核离线编译通过；**未运行新 GPU 探针，未完成机制校准，未完成新模型同图同查询验收**。HBM/HBF 性能结论继续关闭。

## 冻结协议与防止追曲线

`calibration/c5-blind-v1/protocol.json` 的 SHA256：
`7e9b519d34c3247dac30233a0ca704f959dd5e9bcf2345f40c993c379d6ebcd9`。

每个 seed 共118配置：90个独立链/warp/工作集组合、18个CTA/动态共享内存组合、10个缓存干扰组合。开发 seed 501/503；盲测 seed 17011/29009/43003。每配置3次预热、9次记录。盲测源码、cubin/SASS和预测必须在观察盲测前锁定，修复后不能继续将已经看过的数据称作新盲测。未使用盲测拟合，当前连开发 GPU 数据也尚未产生。

原C3/C4系数保留，C5不从这些新曲线反推带宽。每组继续使用10%中位和20% P95误差口径；不能将失败组汇总隐藏。C5尚无可校准的延迟预测器，不会将 unsupported 标作通过。

## 探针所能支持的证据

- 每线程1/2/4/8/16条独立pointer chain，warp数1/4/8。一个链中下一次地址依赖上一次数据；多个链之间可并行。区分独立load指令与合并后的32B sector，不能直接相乘宣布硬件MSHR数量。
- 多CTA使用1/2/4倍SM数量的grid，动态共享内存0/32KiB/66048B。记录每CTA物理SM ID、globaltimer区间和各读取pass时间。不同SM或相邻不重叠区间不能作为同SM争用证据。
- 同kernel内执行 target→独立noise区域→target，noise范围0至8MiB，ca/cg对照；每pass与noise结果都可观察。noise采用真实顺序读取，包含访存和执行开销，不把收益消失唯一归因为cache容量。
- 每CTA/线程做精确结果比较；记录whole-kernel CUDA event、每CTA clock64及globaltimer。event包含两个pass、noise和输出，不当作纯payload服务时间。
- 使用离线编译的cubin执行，避免审查的SASS与实际NVRTC编译内核不同。10个变体0 spill、0 stack frame，寄存器30–64；已有SASS归档，**完整指令依赖审查和运行正确性仍待完成**。

NVIDIA [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) 明确occupancy取决于寄存器、共享内存等资源；因此ILP引起的速度平台不能单独证明物理请求容量。PTX [cache operators](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 定义ca/cg行为，但不提供本实验所需的物理在途请求槽数量。若缺少有效counter或其他可辨识证据，输出 `physical_outstanding_limit=null`，只报告可观察的并发/延迟边界。

## 模型增量与独立验证

`gpu/payload_resources_v5.py` 是**状态/资源子模型，不是新的GPU延迟模型**：

- 显式SM归属、每SM及全设备有限credit，每个credit对应唯一在途32B sector。
- 独立的每SM L1、共享L2、填充及逐出；ca/cg路径分开。
- 合并同sector等待者、仅owner占credit、完成时释放，阻塞请求可重试且不提前消费ID。
- 带未完成请求的依赖launch直接拒绝，不能清空请求伪装恢复。

跨SM同sector全局合并、LRU以及cache容量仍是**模型假设**。这里的合成credit没有映射到A6000真实容量，也没有接入ANNS主路径替代C4；在没有硬件证据时接入任意容量会制造新的未经验证性能数字。

独立list/set参考机覆盖200条随机轨迹、20,000次操作，比较资源状态及cache逐出；10项负向测试覆盖重复ID、非法completion、越界SM/地址/策略、非法容量和未完成边界。另有3项手工CTA重叠oracle及5项负例（含占用设备拒绝），协议hash与split检查通过。远端相关10项CTest全部通过。它们证明实现符合所声明的状态语义，**不能证明硬件按这些假设运行**。

## 阻断及下一步

本轮多次只读检查均见cloudsys02 GPU0 PID1157325、GPU1 PID1215642（TierAgentMem），即使瞬时利用率0%也仍有约15GiB占用。未停止或干扰现有任务。开发探针启动命令被自动审批拒绝，理由是指定GPU1仍被占用可能争用资源；该命令没有执行，不能算作GPU guard实测或负向验收。

等待设备空闲后顺序执行：开发seed正确性与memcheck、数据损坏负例、SASS/occupancy审查；冻结模型预测与源码/cubin锁；执行新盲测。无法辨识物理容量则保持未知，不能靠曲线平台填参数。最后使用原SIFT1M图、原16 fit/48 validation查询与五个beam复验；本轮没有重跑原C4相同输入来充当C5验收。

证据：`gpu/evidence/resident-c5-preflight-20261203/`。此目录只有编译、SASS、CPU测试与状态，没有新GPU性能数据。
