# A6000 B=2048：shared 布局、复制粒度与寄存器存活期联合消融

**结论：已找到保住原驻留能力且降低非 FMA 指令的版本，但没有端到端净收益，不替换已采用主循环。** t4/1 为127 registers/thread、无 spill，实测 occupancy 约33.25%；非 FFMA 指令减少约26.6%，总指令减少约7.9%。发射率却从80.0%降至64.1%，long-scoreboard/issue 从0.530增至1.466。其同步 staging 没有保持原 CUTLASS 全局加载软件流水线，说明少指令与同驻留数仍不足以保证净收益。
紧凑异步 h8/4 虽保住驻留数，但 shared-load 指令变为约3.8倍，并引入12.06B load bank-conflict计数；联合改变粒度和padding的g8/4把该计数降至1.206B，仍未胜出。下一 tile L1 预取把 long-scoreboard/issue 降至1.231，但总指令增多且发射率进一步降至59.4%，端到端退步。以上只约束本轮具体实现，不证明所有异步或向量加载都不可行。

所有编译、GPU 实验、统计均在 cloudsys02 物理 GPU 1（RTX A6000）执行。原 accepted.py、新精确 top-k、carveout50 保持不变。

## 测量口径

Text2Image10M / IVF4096 / nprobe256 / D200 / B2048。固定原索引、查询和 FP32 累加顺序，关闭 TF32；32 GiB pool limit，所有正式运行 live GPU bytes=13,476,601,856。Recall@10=0.993798828125，参考 top10 集合一致率100%。
Endpoint 从 CPU query 输入到 CPU top10 输出，包含路由、分组/打包、GEMM、精确选择、传输；GPU-resident，不包含 embedding、排队或 HBF 硬件读取。每组12轮正反交替配对，95%区间为固定 batch 重复测量的近似 t 区间，不代表跨数据集泛化。

## layout

|方案|GEMM ms|local top-k ms|Endpoint ms|相对同组基线节省 ms|95% CI ms|
|---|---:|---:|---:|---:|---|
|baseline|32.340|10.293|47.162|0.000|[0.000, 0.000]|
|compact|103.051|8.672|115.989|-68.827|[-69.731, -67.924]|
|padded|48.687|9.696|62.682|-15.521|[-16.633, -14.408]|
|transpose8|39.427|10.170|53.972|-6.811|[-7.524, -6.097]|
|transpose16|35.834|10.152|50.468|-3.307|[-4.057, -2.556]|

## address

|方案|GEMM ms|local top-k ms|Endpoint ms|相对同组基线节省 ms|95% CI ms|
|---|---:|---:|---:|---:|---|
|baseline|32.682|10.579|47.759|0.000|[0.000, 0.000]|
|transpose16|36.411|10.059|51.049|-3.290|[-3.775, -2.806]|
|fixed_shared_address|36.039|10.270|50.862|-3.103|[-3.995, -2.210]|

## prefetch

|方案|GEMM ms|local top-k ms|Endpoint ms|相对同组基线节省 ms|95% CI ms|
|---|---:|---:|---:|---:|---|
|baseline|32.530|10.710|47.787|0.000|[0.000, 0.000]|
|transpose16|36.442|10.068|51.085|-3.297|[-3.693, -2.901]|
|fixed_shared_address|35.991|10.242|50.790|-3.003|[-3.870, -2.136]|
|prefetch_next|40.123|10.154|54.691|-6.904|[-7.655, -6.153]|

## Profiler

|内核|regs/thread|occupancy %|issue slots %|非 FFMA warp 指令 B|long-scoreboard/issue|shared-load 指令 B|shared-load bank conflicts B|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|128.000|33.236|80.005|4.076|0.530|0.643|0.000|
|compact|116.000|33.298|23.747|5.335|1.367|2.449|12.059|
|padded|116.000|33.263|55.016|5.598|0.479|2.449|1.206|
|transpose|127.000|33.253|64.066|2.992|1.466|0.640|0.000|
|prefetch|124.000|33.260|59.407|3.433|1.231|—|—|

基线、compact、padded、transpose 额外直接 FFMA 计数均保存于 *_shared_raw.csv；相同 tile 工作为617.398 GFLOP，有用距离工作475.681 GFLOP。非 FFMA 计数按相同距离指令数从总 warp 指令中扣除。NCU replay 时长与普通端到端计时分开；warp stall/issue 不是 wall-time 百分比。

## 实现对应关系

- baseline：上一轮采用的 CUTLASS cfg1，64×128 CTA / 32×64 warp tile。
- compact：h8/4，16-byte cp.async，row-major shared stride8，复制地址/有效谓词提前计算并递增，全局复制与计算双缓冲；不双份预取 warp operand，116 regs，无 spill。
- padded：g8/4，8-byte cp.async，shared stride10，保留相同 CTA、累加和全局布局，116 regs，无 spill。此对照同时改变复制粒度与 padding，是联合消融，不是纯 padding 因果归因。
- transpose8/16：t2/1、t4/1，8/16-byte 全局读取到寄存器，再转置写入原 ColumnMajor A / RowMajor B shared 布局；沿用原 CUTLASS warp MMA 与寄存器 operand 预取。t4=127 regs，无 spill；t2 有20-byte spill stores/loads。
- fixed_shared_address：t4static/1，同步版本固定 shared stage 地址，去掉不必要的地址切换。
- prefetch_next：t4prefetch/1，在固定 shared 地址版上预取下一 K tile 到 L1；124 regs，无 spill，不新增持久 operand 数组。
- 额外筛选：v/h stride8/12/16，各六种同步/异步与 operand 预取模式，g4/stride9 与 g8/stride10；screen_results.json 保留全部结果。stride12/16 的 shared 用量更高，不能仅凭128-register上限声称维持原驻留数。
- 单独提高 DefaultGemm alignment 的 align2 编译失败：原 thread map 每 access 为1元素，不满足向量访问静态断言。保留失败日志，不当成已运行结果。

## 正确性与复现

跨 tile 边界的 (M,N)=(1,1),(33,129),(65,257)，与原基线逐距离位级相等；每个已测试模式重复3次。转置实现仅验证/计时 mode0 的 variants0/1，不把其未使用的其他 dispatch 项视作受支持版本。正式查询每次验证 recall 和 top10 集合，主要对照的答案及所有运行的计时、质量记录已保存。
使用 Nsight Compute 打开 baseline.ncu-rep、compact.ncu-rep、padded.ncu-rep、transpose.ncu-rep、prefetch.ncu-rep；shared 专项报告包含直接 bank-conflict、shared 指令和 FFMA 计数。
远程复现：
```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-gemm-layout-2026-11-20/prefetch_run.py
```

Sanitizer 对 h8、g8 的6种模式，以及 t4prefetch 的2种同步模式运行 memcheck/racecheck；详情见 sanitizer_*.log。其他变体仅声称完成逐距离和真实查询验证。
一次自动生成的预取计时脚本漏列预取版本，保留为 prefetch_*missing_variant*；它不用于预取收益判断。最终 prefetch_results.json 显式包含4种方案。
结果应按各自配对组比较，不用前一轮绝对时间差作收益。不覆盖此前 accepted.py 或原动态库。
