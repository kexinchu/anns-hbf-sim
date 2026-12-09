from pathlib import Path
import json,statistics
p=Path(__file__).resolve().parent;j=json.loads((p/'summary.json').read_text());s=j['summary'];names={0:'不预取',3:'原静态关联＋顺带评分',6:'新评分触发，立即搬运',7:'新评分触发，合并时搬运'}
a=['# 新评分驱动的后继页预取：v17 完整搜索验证','', '## 测量范围','', '延续 v16 的 10M T2I、200D FP32、degree64、beam128、width64、4KiB 页（3个完整向量＋邻居记录）。使用同一 HBXim/HBF 模型与 A6000 实测 GPU 服务时间；HBF 20μs、3个栈，包含 HBF→HBM 可见性与读算重叠。不是实际 HBF 硬件端到端墙钟，也不是官方原版 CAGRA 的性能。', '', '32个历史评估查询，B1/B8 各重复两次、交错策略顺序。每组64条完整搜索结果，共512条。B8为同时到达的8查询，延迟取各查询自身完成时间，不是batch耗时除以8。不是稳态负载吞吐试验，也不代表全局最优。','', '## 结果','', '| Batch | 策略 | 平均响应 ms | p95 ms | Recall@10 | 物理读页/query | 逻辑轮次 | 距离计算 μs/query |','|---|---|---:|---:|---:|---:|---:|---:|']
for B in (1,8):
 for m in (0,3,6,7):
  x=s[f'B{B}_m{m}'];a.append(f'| {B} | {names[m]} | {x["latency_ps"]/1e9:.4f} | {x["p95_ms"]:.4f} | {x["recall"]:.6f} | {x["pages"]:.2f} | {x["rounds"]:.4f} | {x["score_ps"]/1e6:.2f} |')
a+=['','距离计算时间为各查询 GPU 距离内核服务时间之和，与其他请求可能并行，不能直接与其他分项相加当作响应延迟。Recall是查询平均值，非承诺每个查询均≥95%。运输型预取只隐藏读等待，不提前评分；逻辑轮次不变是正确性要求。','', '## 触发与发起的区别','', '| Batch | 策略 | 信号批次/query | 非距离服务 μs/query | 原始预取读取 | 排队转需求 | 真正提前发起 | 需求时已就绪 | 需求时在途 | 提前发起后复用率 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for B in (1,8):
 for m in (6,7):
  x=s[f'B{B}_m{m}'];a.append(f'| {B} | {names[m]} | {x["signals"]:.2f} | {x["signal_cost_ps"]/1e6:.2f} | {x["pref_reads"]:.2f} | {x["queued_promotions"]:.2f} | {x["physically_speculative_reads"]:.2f} | {x["ready_hits"]:.2f} | {x["inflight_hits"]:.2f} | {100*x["issued_prediction_reuse"]:.2f}% |')
a+=['','非距离服务包括原 advance、源节点选择、邻居提取、映射主机信号写入；不是与基线相比的纯增量。原始pref_reads包含排队阶段才转为需求的请求，不能直接拿来称预取命中。','', '## 配对比较与重复性','', '| Batch | 策略 | 相对基线延迟变化 | 配对差 ms | 查询聚类bootstrap 95% 区间 ms | 两次平均 ms |','|---|---|---:|---:|---|---|']
for B in (1,8):
 for m in (3,6,7):
  x=s[f'B{B}_m{m}'];base=s[f'B{B}_m0'];c=j['paired'][f'B{B}_m{m}'];a.append(f'| {B} | {names[m]} | {(x["latency_ps"]/base["latency_ps"]-1)*100:+.2f}% | {c["paired_delta_ms"]:+.4f} | {c["query_cluster_bootstrap95_ms"]} | {x["repeat_mean_ms"]} |')
a+=['','bootstrap仅描述这32个查询的配对差，不覆盖长期硬件漂移或新查询分布。','', '## 审计与边界','', '- 每个控制轮和合并结果独立CPU精确重放；每个新评分信号重建当时最佳节点、旧top10阈值、已知邻接以及seen/attempted过滤。未来需求仅用于离线诊断。','- modes6/7 必须逐查询匹配 mode0 的 top10 IDs、需求页数量、波次hash、距离计算数量和终止轮次。','- 原始DMA通知版本保存在 dma-notification-diagnostic，未混入正式结果。正式版用映射固定内存写入并经CUDA完成事件同步；该服务成本计时。','- 全运行包含资源/状态断言；完整事件账本审计覆盖每次正式运行的第一个burst。迟到预取和128帧压力检查使用单独日志，不混入正式数据。','- immediate/delayed用同一个在线规则，但批次到达组成可以反馈改变源节点和提议集合。proposal_overlap记录差异；不能宣称每次都是完全相同预取集合的纯时点对照。','- 模拟器既有的功能性gather/参数准备与Python/C++离散事件维护不是目标系统服务时间；GPU信号生成和通知实际计时。未额外模拟生产系统主机轮询/入队开销，因此不能将结果直接当部署墙钟延迟。','', '详细协议见 PROTOCOL.md，研究依据见 RESEARCH.md，复现见 REPRODUCE.md；summary.json、tail-diagnosis.json、admission-diagnosis.json保留分组与离线诊断。','']
(p/'REPORT.md').write_text('\n'.join(a))
con=['# 结论与下一步判断','']
for B in (1,8):
 best=min((0,3,6,7),key=lambda m:s[f'B{B}_m{m}']['latency_ps']);con.append(f'- B{B} 本轮最快均值：{names[best]}，{s[f"B{B}_m{best}"]["latency_ps"]/1e9:.4f} ms。')
con+=['','这轮改变了信息来源：从旧前沿/静态页关系，改为刚完成的精确评分。源节点与邻居页都是决策时已知信息。运输型试验保持完整搜索语义，识别的是隐藏读取等待的收益，不是提前评分减少搜索轮次的收益。','', '后续工作应由这几类证据驱动，不能只看命中率：','', '1. **信号成本**：当前每个需求评分批次都执行提取，即使没有有效新预测。这个GPU/CPU协同适配路径的成本不是HBF硬件固有成本，不能据此否定GPU直接发起的实现。优先考虑融合已有缓存推进/必要通知路径，或在设备侧抑制空信号；必须实测，不能把测得成本直接从延迟里减掉当成优化结果。','2. **真正的发起机会**：B8有相当一部分预测在需求到来前没有发起。只调触发时点不保证改善。若尝试为高置信度请求保留发起机会，必须计入其对其他查询需求读取的干扰，并检查整体响应分布。','3. **覆盖关键等待**：少量正确页不等于覆盖当前bulk-wave的等待尾部。tail-diagnosis使用基线尾部作为事后诊断，不能把它当在线特征，也不能将覆盖率直接换算为延迟收益。','4. **改变信息消费时点**：如果目标是减少逻辑依赖轮次，最终需要允许新评分在整波结束前影响后续搜索。那会改变遍历/终止语义，需要新的完整搜索验证；当前运输型结果不能代替该验证。','', '不建议据此继续盲扫邻接权重或直接扩大预取数。首先解决便宜信号与可用发起窗口，再判断预算扩张是否值得。没有证据宣称找到全局最优规则，也没有把已有异步搜索/预取机制包装成新算法。','']
(p/'CONCLUSIONS.md').write_text('\n'.join(con))
with (p/'REPORT.md').open('a') as f:f.write('\n'+ '\n'.join(con))
