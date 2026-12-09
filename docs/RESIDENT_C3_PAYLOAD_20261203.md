# C3 载荷发射、缓存与并发：实现进展与验收阻断

> 历史阶段记录：GPU 后来已释放并完成校准与留出重放。最新结论见 [C3 校准恢复报告](RESIDENT_C3_CALIBRATION_20261203.md)：ANNS 数值门槛通过，但机制验收仍不通过。

## 当前结论

已增加版本化的warp载荷调度与缓存模型、独立微基准和冻结验收入口，但**尚未完成GPU微基准及同图同查询C3再验收**。不能把CPU契约测试通过写成硬件校准通过；没有新的HBM/HBF性能结论。

两张A6000被TierAgentMem编码进程占用，微基准在GPU空闲检查处主动失败，未产生可用于拟合的数据。另一次Nsight Compute尝试返回`ERR_NVGPUCTRPERM`，没有任何kernel被计数器采样；不能报告实测L1/L2命中率。未停止或修改其他任务。

## 0.090ms 与 0.480ms：已经确定与仍未确定

之前beam128后48查询的均值是：C2载荷模型约0.090ms，B2实际载荷区间约0.480ms。两者不是同一种边界：

|成本|C2旧载荷路径|B2实际载荷区间|C3责任|
|---|---|---|---|
|warp地址生成/发射|无；整批逻辑行同时提交|实际发生|独立发射队列与指令流；服务测量包含的部分明确列出|
|有限发射/返回依赖|由HBM队列替代|4个warp，循环加载与共享写入存在依赖|每warp一个依赖指令、有限在途warp-load槽位|
|L1/L2缓存|未表示GPU缓存|可能命中，当前无计数器证据|32B sector缓存、完成后填充、未完成请求合并|
|GDDR6外存服务|使用未经校准的HBM假设|实际A6000 GDDR6|独立微基准的有效服务估计；不据ANN验证误差调带宽|
|shared store与循环推进|未包含|包含|store-only对照估计；显式消费/循环成本|
|CTA barrier和globaltimer边界|未包含|包含|empty对照与阶段末屏障；禁止再次叠加完整GPU包络|

源码可确定：向量加载循环`k=threadIdx.x; k<n*128; k+=128`。4个warp每轮各处理128B，合计一个512B向量；一个最多128向量的阶段包含每warp最多128条循环加载，而不是128个向量同时可发射。实际硬件可以怎样流水、何时发射下一条指令，仍须指令/计数器证据确认；C3的单依赖指令限制是一项可被微基准否定的假设。

在同一64查询的beam128轨迹上，平均每查询读取2880.30个向量、143.67个邻接行，对应约11521.19条向量warp-load、约1,493,102逻辑载荷字节、73.59个载荷阶段。这些是从真实访问ID重新计算的结构计数，**不是新的硬件时间预测**。

由此可以确定旧边界遗漏了发射、缓存、local搬运与同步；还不能定量声称某一项解释了全部约0.390ms差额，也不能把比值当作HBM带宽修正因子。

## C3 实现与假设

`gpu/payload_model.py`提供：

- 从B2相同ID序列重建每warp的活跃lane地址，合并为32B sector，保留逐warp先后依赖。
- 有限在途warp-load槽位、单独issue间隔、加载完成时间、共享写入/循环就绪时间、阶段完成barrier。
- L1/L2完成后填充、fully-associative LRU、未完成sector请求合并；命中与未完成填充区分。模型以warp事务完成为填充点，是明确的简化，不是NVIDIA硬件逐sector微架构证明。
- 固定4个warp-load槽位；28KiB L1是假设，L2容量拟使用设备属性查询值。未模拟真实set/hash/replacement、其他SM干扰、visited/query占用缓存和多CTA争用。不是完整GPU模拟器，也没有替换已有物理HBM bank实现或HBF链路模型。

NVIDIA文档说明compute capability 8.6的统一L1/共享存储总容量128KB、共享部分可配置；这**不能证明**本kernel真实可用L1等于28KiB。[Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/)

32B sector和warp访存合并的概念依据来自官方性能指南；真实cache行为仍需要计数器与微基准核对。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 校准协议已准备，当前没有实测参数

`gpu/payload_probe.cu/.py`使用相同128维加载与129步长shared布局。测量：

1. store-only：共享写入和循环基线；empty：计时/屏障基线。
2. same-row：重复访问同一行。
3. warm-scatter：分散行、同查询3次预热。
4. evicted-scatter：128MiB读取扫描后加载。

后三者是实验处理，不保证分别等于L1、L2、DRAM命中。地址生成等被包含在“load/store减store-only”的有效服务差分中，不能将差分命名为纯DRAM延迟。差分为负或非正时直接拒绝校准，不静默截断或改用ANN数据。

校准只用前16个查询导出的地址、1 warp及n=0/16/32/64/128。2/4/8 warp和其他规模为独立微基准验证。每点5次、逐次checksum，共176点/880个checksum检查；这些数字是待执行协议，**并非已通过结果**。设置了实际GPU数据损坏的checksum负向入口，仍待空闲设备执行。

`tests/resident_c3_acceptance.py`要求完整微基准产物，冻结服务参数/源码哈希后，用此前同图同64查询重新验收：前16拟合非载荷（复用C2冻结表），后48只验证。仍使用中位误差≤10%、P95误差≤20%；全套微基准并发/规模检查另列。无校准文件时失败退出，不创建verdict或假参数。

CPU非载荷经验模型、载荷缓存轨迹、micro有效服务均有适用边界；即使数值门槛通过，也不自动允许HBM/HBF外推。固定48查询已参与开发诊断，不是新的盲测集。

## 已验证的部分

- 150组事件调度器与独立逐时刻调度参考差分。
- 200组独立list-LRU缓存状态转移差分，以及手工预期的填充/合并/逐出案例。
- warp字节守恒、slot敏感性、非法容量/地址/时间/并发等11个负例。
- 参考机发现并帮助修复了槽位释放后发射时间回退的bug；保留`[4,6,0,3]`、2槽位、预期65合成时间单位的回归。测试中的时间常数不是硬件参数。
- 远端7项相关CTest通过；微基准和搜索交叉检查CUDA源编译成功。独立NVCC反汇编不是实际CuPy NVRTC执行二进制的证明。
- 无校准文件时的fail-closed检查通过。

性能计数器权限、空闲GPU，以及尚未运行的微基准/同图再验收都仍是未关闭项。当前状态应读作`hardware_acceptance: pending/blocked`，不能沿用C2的数值误差充当C3结果。

## 复现入口

```sh
# 仅在GPU空闲时执行；脚本再次检查，不停止其他进程。
CUDA_VISIBLE_DEVICES=<free-A6000-uuid> python gpu/payload_probe.py \
  --reference /path/to/resident-b2-warmdiag/results \
  --dataset /path/to/sift --out fresh-micro
python tests/resident_c3_acceptance.py \
  --input /path/to/resident-b2-warmdiag/results --micro fresh-micro \
  --nonpayload-model /path/to/resident-c2-warmdiag/frozen-model.json --out fresh-C3
```

模拟器运行墙钟仅用于工具效率记录，任何模型输出都不得用墙钟换算成硬件QPS。
