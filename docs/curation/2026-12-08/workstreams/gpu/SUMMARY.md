# GPU 执行资产盘点交付

2026-12-08。只读原件；未复制、移动、删除、暂存、提交、推送或运行新 GPU 实验。交付仅写入本 gpu 工作流目录。

## 文件级结果

逐文件核实并 SHA256：**6,372 个实际文件，3,995,217,819 bytes（3.721 GiB）**。排除条目 13 个，详见 exclusions.json，未逐文件 hash 被排除的缓存/build/vendor，也没有删除。

| action | 文件数 | bytes |
|---|---:|---:|
|archive-invalid|25|1,705,352|
|external-artifact|5,241|3,935,554,327|
|keep-code|377|1,887,193|
|keep-evidence|729|56,070,947|

manifest.jsonl 每行对应一个实际文件，target 始终保持 `experiments/gpu-execution/<原source>`；external-artifact 额外给出 `artifacts/gpu-execution/<原source>`，这是建议位置，不是已搬迁地址。无效外部原件也保留 `status` 与原因；不能只按 action 过滤默认结果。superseded_by 指向明确修正版/说明时可为目录或报告；未知替代关系为 null，不能按日期推断。

Git 候选是源码、报告、协议、精简 JSON/CSV 汇总与审计。日志、NCU/NSYS/SQLite、压缩包、二进制、原始数组、逐查询结果包和大于等于10MiB的文件均保留为外部工件；小型查询/答案二进制同样外置以遵守 CONTRIBUTING。没有把几千个逐查询结果全收录 Git。冻结源码不去重删除；negative result 不作为排除理由。

## 优先保留与语义边界

- **pageflow final/**：当前优先入口，页流 FFMA、页组与 TC 的匹配实现对照；根目录初版 TC 未跳过空评分页且部分计时中止，明确不用于最终比较。最终是 A6000 GDDR6 完整页后端的 GPU 查询时间，非物理 HBF/HBM；8 query 探索结果，非独立大样本确认。
- **resident**：保留 RUNBOOK、冻结 cooperative kernel、reference、边界/质量门控和普通计时；32页信用、64MiB活动缓存，完整后端驻留显存。超过活动缓存容量显式失败，未证明 out-of-core serving。
- **scorepaths final_v3/**：FFMA、原生 half2、register MMA 三路径与共同终局重评分；final_common 的空评分 MMA 已被替代，不作默认表。profile wrapper 末尾多余 PY 导致127发生在采集/导出完成之后，不能一概丢弃已有效的报告；保留 PROFILE_WRAPPER_NOTE 和 profile_as_run.sh。
- **opt/batch/CTA**：CPU 驱动 GPU 搜索、阶段 CUDA 测量和 EventLab/OnlineHbm 条件 I/O 分开。warm Graph 成本不是完整硬件 HBF 查询校准。initial_evidence 的页对齐失败隔离；batch invalid_timer_quantization 的直接 globaltimer 约1024ns量化产生零中位数，明确作废，最终成本来自 fifo_order。multiwarp/FP16/profile 保留源码、数值/轨迹审计与负收益，不把计数器样本转换为可相加的时延。
- **distance / crosscard**：合成距离核、FP8软件解码和缓存/访存诊断；存储转换通常不在核计时，局部 top32 重合不能称 ANN recall。跨卡相同源码/输入不等于相同驱动、频率和环境。
- **strong-kernels / endtoend / CUTLASS**：固定候选 rerank 与全 IVF raw-list scan 是不同工作量；保留逐步强化基线。端点包含的分组、转换、选择/合并、H2D/D2H按各报告界定；PCIe全量刷新是压力对照，不是 HBF 实测。
- **shape-topk → official-topk → epilogue**：形状缓存 top-k 的早期约11%收益在官方 whole-list强基线下消失；原测量保留但不可推广为当前最强基线收益。融合减少分数物化却增加局部输出/合并成本的负结果继续保留。
- **dynamic CAGRA / persistent / cagra-kernel / cagra-stage**：既有动态搜索本就在GPU推进，不能人为切开制造CPU依赖；选择器资源冲突、距离缓存有限收益不证明 persistent runtime 必需。阶段 warp 周期不是可相加请求 wall 分解，采样 NCU 时间不替代普通吞吐。stage 只有本地源码/报告，原始测量仍是待恢复缺口。
- **anns-distance-shapes**：保留 BIGANN D128/u8 exact语义、匹配32MiB扰动 INT8-v2、CPU审计和 stream 修复。INT8 API成功不是 Tensor Core 指令证明；无扰动v1是对照而不是v2替代。静态评审当时“prepared”描述与后续完成的 audit 共存，不能只看旧标题判断未执行。失败 stream/profile 不污染已修正主结果。

所有 Nsight/CUPTI、普通 CUDA event、CPU wall、条件模型结果必须按原测量边界引用。源码哈希相同不意味着数据或计时边界相同。旧PASS与本次AST/哈希检查不合并成“重新验收通过”。

## 范围核对

| 源范围 | 实际文件数（不含排除目录） | bytes |
|---|---:|---:|
|anns-distance-shapes-2026-11-19|521|34,523,812|
|anns-distance-shapes-2026-11-19-evidence.tar.gz|1|14,204,195|
|hbf-cagra-kernel-2026-11-19|251|178,923,311|
|hbf-cagra-stage-2026-11-19|9|45,942|
|hbf-cutlass-2026-11-19|79|5,131,304|
|hbf-distance-a6000-2026-11-19|9|68,581|
|hbf-distance-crosscard-2026-11-19|25|612,199|
|hbf-dynamic-cagra-2026-11-19|204|51,828,017|
|hbf-epilogue-topk-2026-11-23|71|8,427,528|
|hbf-gpu-endtoend-2026-11-19|70|1,733,021|
|hbf-gpu-strong-kernels-2026-11-19|26|636,807|
|hbf-official-topk-2026-11-20|48|5,968,031|
|hbf-persistent-2026-11-19|16|1,332,355|
|hbf-shape-topk-2026-11-20|110|19,424,296|
|trace-page-layout-10m-2026-12-03/single-query-batch-20261206|1,579|928,529,995|
|trace-page-layout-10m-2026-12-03/single-query-batch-20261206-evidence.tgz|1|69,589,765|
|trace-page-layout-10m-2026-12-03/single-query-cta-20261207|1,218|1,138,733,975|
|trace-page-layout-10m-2026-12-03/single-query-cta-20261207-evidence.tgz|1|89,025,784|
|trace-page-layout-10m-2026-12-03/single-query-fp16-profile-20261207|26|36,588,349|
|trace-page-layout-10m-2026-12-03/single-query-multiwarp-20261207|420|308,680,830|
|trace-page-layout-10m-2026-12-03/single-query-opt-20261206|511|255,393,788|
|trace-page-layout-10m-2026-12-03/single-query-opt-20261206-evidence.tgz|1|21,816,562|
|trace-page-layout-10m-2026-12-03/single-query-pageflow-20261207|556|414,352,218|
|trace-page-layout-10m-2026-12-03/single-query-profile-20261206|20|2,876,781|
|trace-page-layout-10m-2026-12-03/single-query-resident-20261207|74|59,283,310|
|trace-page-layout-10m-2026-12-03/single-query-scorepaths-20261207|525|347,487,063|

已解析 266 个 Python 文件；AST失败 0 个，详见 checks.json。仅语法检查；不验证 CUDA/C++、动态exec和运行时依赖。verify_manifest.py 独立重读核实文件清单及哈希，结果记录于 verification.json。

DEPENDENCIES.md 列出本地真实缺失、可复用副本、远端易失路径和总集成事项；未联系远端，所以不宣称远端工件已经丢失或仍可取得。盘点已完成，阻塞的是实验完整复现与发布前数据定位。
