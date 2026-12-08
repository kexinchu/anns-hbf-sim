import json
from pathlib import Path
P=Path(__file__).resolve().parent;rows=json.loads((P/'summary.json').read_text());r={x['name']:x for x in rows};sens=json.loads((P/'sensitivity.json').read_text());abl=json.loads((P/'ablation_summary.json').read_text());bf=json.loads((P/'bf16_reference.json').read_text())
labels={'native':'官方压缩 CAGRA + BF16 rerank','page_L128':'同图、同布局的按页点图','blockpq_L1024':'64 向量块图 L=1024','blockpq_L2048':'64 向量块图 L=2048'}
s='''# 10M / A6000 / BF16 块图：第一阶段实验结果

这版块图没有通过“减少页、sense、搜索依赖轮数”的门槛。它不是最优块图算法的否定，但当前证据不支持继续把性能希望放在更快 GEMM 上。

## 协议与实现边界

- 所有构建、搜索、GT、回放、汇总均在 cloudsys02 远程执行；两张 RTX A6000。未在本机运行数值实验。
- 官方 Text2Image 前 10M，D=200，inner product；使用独立 FP32 exhaustive top-10 GT。查询原文件行 20000:24608，前 512 用于验证，后 4096 用于最终测试。布局与 PQ 训练不用测试查询。
- B=64；每批冷启动原向量缓存，GPU 导航索引常驻。不是跨批持久缓存或到达流结果。当前只完成第一阶段 B=64，未宣称完成 B=1/2048 与流水线系统。
- 主目标 recall@10 >=0.95。各算法在验证集调参；官方与高召回块图均达到约 0.97。保留低召回/失败配置，不拿它们当赢家。
- 服务 GPU 上限 2 GiB；记录 GPU 使用量，并额外计费 CPU 导航状态/缓存镜像/缓冲。CPU 原向量 backing 仅充当 HBF 数据源；离线构建不受查询预算限制。CPU 状态计费是数组大小加控制元数据估计，不是全进程 RSS 峰值证明。
- 原图由官方 CAGRA 创建，degree=64。图邻接贪心分组，每块恰好 64 向量，无复制。保留原图边及桥接机会；保留目标向量 ID 作为 PQ witness，在查询时映射到块，去重/聚合。并非已完成最优块级图构造与边剪枝。
- BF16 原向量/查询、FP32 累加；块向量按 208 维对齐。每块向量 7 个 4KiB 页、邻接 4 页，共 11 页。实际按需读取被选向量的邻接页，不把每块当成一次 sense。
- 块路由使用 25-byte/vector PQ witness，块内评分后选择 r=1 个向量展开。质心路由和 r=4/16 在验证集表现较弱。所有这些只是验证集选择，不是测试集调参。
- 同图按页点图：相同原图/物理布局，读到一页后顺带评分已完整包含的向量。它是机制消融，使用自写 CPU 控制器，不冒称官方 GPU 实现。
- 最强已跑通外部图基线：cuVS 26.02 原生压缩 CAGRA，degree=16、PQ52、8bits、VQ1024；itop=2048、R=1024、width=2。用精确 MIPS→L2 扩维支持官方压缩路径，最终对同一原向量做 BF16 rerank。官方导航使用其支持的压缩计算类型，不宣称全路径原生 BF16。
- 官方基线的图和压缩码能够在预算内常驻，因此只有最终 rerank 读原向量。两种索引允许不同结构，以相同资源与召回目标比较；另用同图消融隔离块化影响。

## 独立测试：访问行为

| 路径 | Recall@10 | 冷页/查询 | sense/查询（模型） | 搜索展开轮/查询 | GPU+计费CPU峰值 GiB |
|---|---:|---:|---:|---:|---:|
'''
for x in rows:
 s+=f"| {labels[x['name']]} | {x['recall']:.5f} | {x['pages_per_query']:.1f} | {x['senses_per_query']:.1f} | {x.get('search_rounds_per_query',float('nan')):.2f} | {x['peak_charged_bytes']/2**30:.3f} |\n"
s+='\n官方 CAGRA 未导出内部 GPU 搜索轮数，表中 NaN 不是零；它只有一个最终原向量 HBF 请求阶段。其他行是每查询展开轮，不等同物理 I/O 次数。sense 来自实际 cache-miss trace 回放；主模型内 bank buffer 命中为零，故 sense 数等于新增读取页数。\n'
x=r['blockpq_L2048'];n=r['native'];p=r['page_L128']
s+=f"\n高召回块图页数是官方基线的 **{x['pages_per_query']/n['pages_per_query']:.2f} 倍**页。低档块图即使只有 {r['blockpq_L1024']['recall']:.4f} 召回，页数也为按页点图的 {r['blockpq_L1024']['pages_per_query']/p['pages_per_query']:.2f} 倍，展开轮为 {r['blockpq_L1024']['search_rounds_per_query']/p['search_rounds_per_query']:.2f} 倍。\n"
s+='''
## 时间：实测与模型严格区分

下表是 4096 查询、64 批的均值，单位 ms/批。GPU 列为数据就绪后的 CUDA event 区间，不包含 CPU 原向量供数等待；包含对应算子的发射区间，不等同纯 ALU 活跃时间。块图/按页图的 frontier、visited、top-k 主要由 CPU 控制器完成，因此 GPU 列不是完整搜索算法成本。官方列则包含 GPU 导航与 rerank/top-k。

| 路径 | GPU 就绪后算子区间（含 gather） | CPU 供数搜索循环 wall | 其中供数 | 扣供数后的循环 |
|---|---:|---:|---:|---:|
'''
for x in rows:s+=f"| {labels[x['name']]} | {x['gpu_compute_ms_per_batch']:.3f} | {x['cpu_fed_wall_ms_per_batch']:.2f} | {x['feed_ms_per_batch']:.2f} | {x['no_feed_wall_ms_per_batch']:.2f} |\n"
s+='''
前表搜索循环不包含全部查询准备，不能称完整请求 E2E。为补齐边界，额外在同一张 A6000 对预先固定的独立测试首批 64 查询做 3 次完整请求复核，下面报告中位数；包含缓存重置、查询准备、状态初始化、数据供给、检索与结果返回，排除一次性的索引加载。它是一个固定 batch 的复核，不是 4096 查询的全分布延迟。

| 路径 | 完整 CPU 供数 E2E ms | 供数 ms | E2E 扣供数 ms |
|---|---:|---:|---:|
'''
for name in ['native','page','blockpq']:
 z=json.loads((P/f'endpoint_{name}.json').read_text());import numpy as np
 s+=f"| {name} | {np.median([a['outer_wall_ms'] for a in z]):.2f} | {np.median([a['feed_ms'] for a in z]):.2f} | {np.median([a['outer_without_feed_ms'] for a in z]):.2f} |\n"
s+='''
CPU-fed 原型存在明显的 Python/C++ 控制和 CPU 缓存管理开销，不能将其巨大 wall 差距解释为块图算法的固有 GPU 成本；它也不是 HBF 实机测量。最终测试为预热后一次全查询遍历，未做多次全测试的稳定性置信区间。不同 GPU 实验可能共享主机 CPU，故 CPU wall 仅作为原型诊断。

## HBF 模型与“计算免费”下界

3 TB/s，16 channels，每 bank 两个 buffer；主情景 512 banks、12us sense。同 bank 请求完成后才继续，计入 bank 排队与通道传输。按实际 phase 依赖回放，不提前知道尚未暴露的后继；尚未实现完整因果在线 prefetch 系统。下面 GPU+HBF 是服务时间模型，**不含 CPU 控制与未校准的 HBF→GPU 接收成本，不是 HBF 端到端实测**。

“零 GPU 下界”放开所有 phase 依赖，将计算设为零，并取 max(最忙 bank 的 sense 工作量, 总读取带宽工作量)。固定访问轨迹、固定 cache miss 集合，不删除重复 cache miss；是极乐观下界，不是可实现调度。

| 路径 | banks / sense us | phase 依赖下 HBF ms | GPU+HBF 串行服务 ms | 零 GPU、全局可见请求的下界 ms |
|---|---:|---:|---:|---:|
'''
for a in sens:
 if a['name'] in ['native','blockpq_L2048']:
  s+=f"| {labels[a['name']]} | {a['banks']} / {a['sense_us']:g} | {a['phase_barrier_hbf_ms']:.3f} | {a['gpu_plus_serial_hbf_ms']:.3f} | {a['zero_gpu_ideal_bank_lower_bound_ms']:.3f} |\n"
s+='''
这个下界用于判断固定访问模式能否靠更快 GPU 挽救，不能证明所有其他块布局/导航算法均不可行。bank 并行度与 sense 假设必须保留敏感性，不能只选有利情景。

## GPU 形状与量化复核

'''
s+=f"- 高召回块图实际每个就绪块平均只有 {r['blockpq_L2048']['block_tasks_per_unique_wave_block']:.4f} 个 query-task；B=64 并没有变成同块 m=64。\n"
s+='- Nsight Systems 确认 m=1 实际为 cuBLAS BF16 `internal::gemvx`/`gemv2T`。补到 m=8 使用 `magma_sgemmEx_kernel`；不能从 API 名或 BF16 输入推断已达到 Tensor Core 峰值。\n'
s+=f"- 验证集同一批 64 查询、L=1024、三次中位数：m=1 距离阶段 {abl['m1']['gpu_distance_ms']:.3f} ms，pad8 {abl['pad8']['gpu_distance_ms']:.3f} ms；gather 分别 {abl['m1']['gpu_gather_ms']:.3f}/{abl['pad8']['gpu_gather_ms']:.3f} ms。输出顺序完全相同：{abl['ordered_answers_identical']}。这是 padding 消融，不代表已穷尽 CUTLASS 最佳实现。\n"
s+=f"- BF16 全量精确搜索对 FP32 GT 的召回为 {bf['bf16_exhaustive_recall_vs_fp32']:.5f}，搜索损失明显大于量化损失。\n"
s+='''- NCU 硬件计数器访问返回 ERR_NVGPUCTRPERM；未获得 Tensor Core/FMA 利用率。保留错误日志。Nsight Systems 时间线可打开查看，但不是 NCU 指令计数证明。

## 结论与下一步边界

本版“保留向量图边、64 向量块扫描、PQ witness 路由”未减少读取或依赖。与能把压缩导航常驻 GPU 的成熟图基线相比，块扫描读入大量未成为有效后继的向量；局部空间接近没有自动转化为导航收益。真实 frontier 的多查询共享又很低，padding 无法凭空创造有用计算。

因此当前应停在第一阶段，不把它包装成成功的 HBF 新算法，也不把 CPU 原型 wall 当作最终 GPU 实现输赢。下一次值得做的算法改动必须先改变访问轨迹：例如压缩且可常驻的块级导航、保留边界/长程连接的块构造，并在相同预算下先证明更少 raw pages/依赖。块化、GEMM、预取的简单组合不能预先作为 novelty。未实施完整 Starling/OctopusANN 对照或跨 batch/SLO 测试，不能声称找到了全局最强图基线或否定整个研究方向。

## 复现与工件

远程目录：`cloudsys02:/home/kec23008/hbf-blockgraph-2026-11-24/`。Python：`/home/kec23008/miniconda3/envs/gpu-anns/bin/python`。

- `summary.json`、`sensitivity.json`：统计与模型；`test_*.json`：每批实测；`answers_*.npy`：逐查询输出。
- `trace_*_*.npz`：实际 miss-page sequence、phase 边界与计算时间；均保留远程。
- `index_metadata_audit.json`：运行时核验最终索引 degree=16；构建 JSON 曾继承 degree=32 的旧字段，保留原文件并单独更正。
- `gt.npz` / `gt_bf16.npz`、`queries.npy`、`order.u32` / `inverse.u32`、`sha256.json`：精度与溯源。
- `block_timeline.nsys-rep` / `pad8_timeline.nsys-rep`：Nsight Systems GUI 打开即可观察 CUDA 核、拷贝、空隙。
- `endpoint_*.json`：完整请求计时边界复核；`ablation_*.json`：padding 消融。
- `native_mips.idx` 的 degree32/PQ52 版本超预算，不进入有效结果；PQ26 版本构建成功但搜索核不支持；官方 R=2048 请求超过本版本 top-k<=1024 限制。失败日志均保留，最终使用 degree16/PQ52/R1024。
- 高召回块图完整测试：`CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=8 .../python test_frozen.py blockpq 2048`。
- 官方完整测试：`CUDA_VISIBLE_DEVICES=1 NATIVE_INDEX=native_mips16.idx OPENBLAS_NUM_THREADS=8 .../python native_test.py`。
'''
(P/'REPORT.md').write_text(s)
