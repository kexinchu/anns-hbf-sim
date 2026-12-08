# 最快 IVF-Flat 组合：端到端吞吐预算

固定 B=2048；CUTLASS grouped FP32 GEMM + cuVS distributed whole-list exact top10。
数据来自本目录 summary.json 的 12 轮无 profiler 配对测量；图中真实时间线来自 full_vs_composed.trace.json。新硬件计数器另见 best_diagnosis-details.txt。

|阶段|毫秒|端点占比|
|---|---:|---:|
|输入传输|0.439|0.9%|
|粗路由|0.820|1.7%|
|分组 / 打包准备|1.633|3.4%|
|距离 GEMM|34.251|71.2%|
|局部精确 top-k|10.216|21.2%|
|全局合并|0.655|1.4%|
|结果传回|0.057|0.1%|
|端点残差|0.023|0.0%|

有效 FLOPs=475,681,488,800；端点 48.093214 ms；端点有效吞吐 9.8908 TFLOP/s。
GEMM 有效吞吐 13.8879 TFLOP/s；非 GEMM 时间 13.841715 ms。

以下是串行、其他成本不变的假设模型，不是实测：
- 38 TFLOP/s 端点目标：12.5179 ms。
- GEMM 有效吞吐达到 38 TFLOP/s：端点 26.3596 ms，18.0458 TFLOP/s。
- GEMM 零成本：34.3658 TFLOP/s。
- 局部 top-k 零成本：12.5585 TFLOP/s。

38.7 TFLOP/s 是 A6000 标称 FP32 算术峰值，不是 ANN endpoint 吞吐保证。有效 FLOPs 排除 padding、选择、地址计算等工作。保持 FP32 计算约束，不能以 TF32 / BF16 Tensor Core 峰值替换该上限。

优先问题：GEMM 的 tile 浪费和非 FMA 指令/依赖；寄存器限制下的可驻留 warp 数；精确 top-k 的扫描、同步与分数矩阵读写。需要以完整端点检验，不能把 warp stall 百分比直接画成独立可消除的毫秒数。

## 本轮新增 NCU 实测

|计数器|GEMM|cuVS top-k|
|---|---:|---:|
|每线程寄存器|128|47|
|Achieved occupancy|33.24%|79.61%|
|Issue slots busy|74.09%|57.93%|
|No eligible warp|25.89%|42.06%|
|DRAM throughput|54.95%|64.19%|

GEMM 寄存器限制使最多驻留 4 CTA/SM；FMA 管线活跃约 53.3%，该指标包含整数乘加，不直接等于 FP32 峰值百分比。top-k ALU 约 64.8%，存在明显 L1TEX scoreboard 数据依赖等待；高 occupancy 不等于每周期都有可发射 warp。

NCU replay 固定/采样 SM 时钟约 1.41 GHz，GEMM 39.22 ms，top-k 10.54 ms；只用于诊断，不替代无 profiler 的阶段延迟。不能把 profiler 自动生成的 estimated speedup 当作可兑现的端到端收益。
