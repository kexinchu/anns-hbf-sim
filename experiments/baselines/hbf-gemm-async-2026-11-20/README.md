# B=2048 A6000：主循环精简与异步复制消融

2026-11-20。本轮所有编译、实验、统计与图像渲染均在 cloudsys02 的物理 GPU 1（RTX A6000）执行。

**结论：本轮没有超过已采用强基线的改动，不替换当前主循环。** 保留上一轮的 CUTLASS cfg1、原物理索引布局、寄存器缓存精确 top-k、carveout50。异步重叠比同族“复制后立即等待”版本快，但仍比已具备软件流水线的 CUTLASS 基线慢。

## 最终完整端到端结果

相同 Text2Image10M、IVF4096、nprobe=256、D=200、B=2048、同一批独立测试查询；FP32 SIMT、TF32 关闭、32 GiB pool limit。端点为 CPU query 输入到 CPU top10 输出，包含路由、GPU 分组/打包、GEMM、选择、传输。新 top-k 和缓存优化在所有方案中保留。

冻结候选后的 12 轮正反顺序交替配对均值：

|方案|GEMM ms|local top10 ms|完整 endpoint ms|有效 TFLOP/s|
|---|---:|---:|---:|---:|
|已采用强基线|32.800|10.476|47.811|9.949|
|自定义精简同步主循环|38.474|10.054|52.917|8.989|
|cp.async + 立即等待|44.724|9.775|58.842|8.084|
|cp.async + 双缓冲重叠|38.089|10.274|52.810|9.007|

上述三个自定义主循环使用同一 relaxed family，均无编译器 spill，均有寄存器级 warp operand 预取，均使用相同 64×128 tile、相同输入和输出布局。异步立即等待与重叠的同步位置/次数不同，收益是整体重叠调度的效果，不声称仅改变了一条等待指令。

重叠相对立即等待的端到端延迟减少约 10.3%；但相对强基线慢 **4.999 ms，约 10.5%**。配对“节省”的近似 95% t 区间为 **[-5.818, -4.180] ms**。因此本轮新增可采用收益为 **0**。

所有正式结果 recall@10 **0.993798828125**，参考 top10 集合一致率 **100%**。GPU live allocation 均为 **13,476,601,856 bytes**。固定 query batch 的重复运行不代表跨 workload 泛化；不同轮基线的绝对时间波动不能当成优化收益。

`final_results.json` 的 `best_candidate` 与 `overlapped_async` 最终指向同一个 relaxed/5 内核。前者是自动候选选择后的重复测量，不是另一项优化；上表仅保留一次，不把两组标签差异解释成收益。

## profiler 验证：指令减少没有转成发射效率

本轮重新采集强基线、无 spill 异步立即等待、无 spill 异步重叠的相同 Nsight Compute sections。默认 profiler 时钟约 1.41 GHz；NCU kernel replay 时长单列，不替代上面的普通 endpoint 测量。

|指标|强基线|异步立即等待|异步重叠|
|---|---:|---:|---:|
|NCU kernel duration|36.339 ms|51.789 ms|44.207 ms|
|执行 warp 指令|13.723 B|13.885 B|13.555 B|
|距离 FFMA 指令占比|70.30%|69.48%|71.17%|
|发射槽利用率|79.97%|56.66%|64.91%|
|FMA 管线利用率|57.51%|42.72%|49.06%|
|registers/thread|128|167|159|
|实测 occupancy|33.24%|24.94%|24.93%|
|long-scoreboard / issue|0.529|1.258|0.607|
|固定延迟执行依赖 wait / issue|0.412|0.485|0.511|

同样的 tile 与 200 维累加，仍执行 **617.398 GFLOP**，有用工作 **475.681 GFLOP**，padding 未减少。额外单 pass 直接计数确认重叠版 FFMA thread count 为 308,699,136,000，FADD/FMUL 均为 0（`overlap_fma_counts.json`）。距离 FFMA warp count 为 9,646,848,000；从执行总指令扣除它，强基线非距离 FFMA 指令为 **4.076 B**，重叠版为 **3.908 B**，减少约 **4.1%**。总指令数只减少约 **1.22%**。

收益没有兑现的直接证据：原基线每 SM 可驻留 4 个 128-thread CTA；159 registers/thread 的重叠版只能驻留 3 个。没有 spill 不等于没有资源代价。更多地址/双缓冲/operand 状态的存活使寄存器压力上升，occupancy 从约 33% 降至 25%，发射效率下降约 15 个百分点，抵消了少量指令减少。

重叠确实有效：相对异步立即等待，它把 long-scoreboard/issue 从 1.258 降到 0.607，发射效率从 56.7% 提高到 64.9%。但 CUTLASS 基线已经在将全局加载、shared/寄存器预取与 FMA 重叠，不能用“异步立即等待”作为唯一基线。

这些 warp 等待指标是每条 issue 对应的聚合 warp 周期，不是 wall-time 比例。FMA 管线指标也包含该执行管线承载的其他指令，不能当作纯距离 FLOPs 百分比。

## 实现和消融范围

所有自定义计算仍使用 CUTLASS 的 FP32 warp MMA 与累加器映射；只重写 CTA 数据加载、shared staging 与调度。保留原分数矩阵和新精确 top-k，不引入新索引副本或近似选择。

- **同步精简主循环**：专门针对 D=200、64×128 tile 生成寻址与边界处理。
- **标量 cp.async**：4-byte copy 直接写入原来转置后的 shared operand 布局，包含 invalid lane 的 zero fill、commit、wait 与 CTA barrier。
- **双缓冲重叠**：先预取 tile0；计算当前 tile 时复制下一 tile；消费前 wait，复用缓冲前 CTA 同步。SASS 中保存了实际 `LDGSTS`、`LDGDEPBAR`、`DEPBAR`，不只是给普通 memcpy 改名。
- **寄存器资源对照**：原 128-register 上限下多个异步版本 spill；放宽 launch bounds 后消除 spill，但 occupancy 降低，形成上表正式对照。
- **16-byte copy**：改变 shared operand 布局而不改变原索引布局，测试向量同步与异步复制。它改变了 shared 读法及 footprint，没有胜过基线。
- **地址存活期缩短**：将复制地址计算集中到 inline PTX，部分串行异步版本消除 spill，但重叠版仍未胜出。
- **单侧 operand 预取**：分别只预取 A/B，仍未得到净收益。
- **8-warps/CTA**：保留 64×128 tile 和总 FLOPs，分摊每线程累加器；测试 2/3 CTA launch bounds，仍未胜出。
- **CUTLASS K 循环 2×/5× 展开**：保持原管线而改变展开策略，出现小量 spill，完整 endpoint 约 54–56 ms；不采用。不能仅凭展开减少循环控制就推断收益。

以上负结果只约束这些具体实现，不证明所有异步主循环都不可行。代码生成器、源文件、编译资源报告、SASS 和所有中间失败日志均保留。

依据 [NVIDIA PTX 文档](https://docs.nvidia.com/cuda/archive/11.0/parallel-thread-execution/index.html)，cp.async 的发起与完成等待分离；本实现按完成等待与 CTA 同步规则消费/复用 shared buffer。原 CUTLASS `mma_pipelined.h` 的 global prefetch 和双份 warp fragment 逻辑保留在依赖与 unroll override 中，可直接对照。

## 正确性检查

- 每次真实 retrieval 都校验 recall 与参考 top10 集合。
- 初版、16-byte 向量版、最终分析用 relaxed 版分别做了跨 tile 边界的逐距离比较：M/N 为 (1,1)、(33,129)、(65,257)，六个模式各重复三次；相对已采用基线的分数位级一致。
- 三类版本的 Compute Sanitizer memcheck 均为 0 errors，racecheck 均为 0 hazards/0 warnings。
- 其他未采用的调参版本保留真实查询的 top10/recall 验证，但不把它们都描述成通过了 sanitizer。

## 可以推出的下一步约束

本轮证据支持把优化目标设为 **总指令工作量与持续发射能力的乘积**。在重叠版只减少总指令约 1.22% 的情况下，若其他条件接近，要胜过基线，发射槽利用率需保持在约 79% 附近；实际只有约 65%。这是一项简化模型门槛，不是新实测收益。

后续候选需要同时解决复制粒度、shared operand 读法、寄存器存活与并发。当前 row-major 向量数据适合沿 K 做 16-byte copy，而原 warp MMA 的高效 shared 向量读取采用另一种排列；本轮直接替换布局没有解决这一折中。单纯增加 pipeline 状态或再次压寄存器上限已给出负证据。

当前采用路径仍是 `/home/kec23008/hbf-gemm-issue-2026-11-20/accepted.py`，本轮未覆盖它或此前动态库。

## 工件与复现

- `summary.json` / `final_results.json`：正式配对结果，阶段耗时、内存、召回与区间。
- `baseline.ncu-rep`、`serial.ncu-rep`、`overlap.ncu-rep`：可用 Nsight Compute GUI 自行查看。
- `*_details.txt` / `*_raw.csv` / `metrics_summary.json`：同口径硬件计数器。
- `results.png`：端到端和发射效率对照图。
- `kernel_correctness.json`、`vector_correctness.json`、`relaxed_correctness.json` 与 sanitizer logs。
- `build*.log`：寄存器、shared 与 spill 报告；`relaxed_sass.txt` 为硬件指令证据。
- `source_hashes.txt`：源代码、库、CUTLASS override、原强基线、新 top-k、查询数据哈希。

远程完整复现：

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 \
  /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
  /home/kec23008/hbf-gemm-async-2026-11-20/final_run.py
```

这些是 GPU-resident IVF full-list retrieval 结果，不含 embedding、排队、索引构建，不是 HBF 硬件实测。这里没有新的端到端收益，也不把异步重叠相对弱串行对照的收益当作系统新颖性。
