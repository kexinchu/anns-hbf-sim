import json
from pathlib import Path
s=json.load(open('summary.json'));a=json.load(open('FINAL_ACCEPTANCE.json'))
names={'0':'不预取','10':'旧融合规则＋查询级仲裁','12':'融合部分前沿top8＋同一仲裁'}
lines=['# 融合部分前沿top8：同预算完整搜索对比','', '固定查询集上的完整搜索和审计已经完成。结论只针对本次实现、工作负载和HBF模拟配置；不把高预测精确率或ready-hit直接等同于性能收益。','', '## 质量与公平性','', '上一轮新查询在beam128/width64下的精确recall为94.375%，未达到用户要求，不能用于95%门槛下的性能结论。保留这一未达标点；不删除难查询。三组统一使用beam256/width64后，固定q5000..5031上recall@10均为97.1875%。这是一次共同质量修正，没有参数扫描。','', '同一10M、D200 FP32、度64图和BFS布局；同一hbf-anns-sim/HBXim服务模型、20μs读延迟配置、A6000 GPU1、8192帧、1024页评分批次。模式0/10/12；两轮旋转/反转顺序，384次完整搜索。B8每组8查询同时到达，延迟为每查询返回减到达，未用批次完成时间除以8。','', '旧融合规则在当前评分批的最佳节点同时超过本轮已评分最佳值和上一轮已提交top10边界时，提取该节点的邻居页。新规则维护已完成评分前缀中的未展开top8，只从本批刚评分、仍满足公共beam边界的节点提取邻居页；两组使用相同查询级仲裁。新旧预取均最多64个活跃预取页/查询，单个候选包最多64页，同一全局预取帧上限和到期/取消规则。相同预算指相同容量上限，不强制实际页数相等。','', '## 完整响应延迟','', '| B | 条件 | 平均响应 ms | P95 ms | 第1轮均值 ms | 第2轮均值 ms |','|---|---|---:|---:|---:|---:|']
for B,d in s.items():
 for m,z in d['modes'].items():lines.append(f"| {B} | {names[m]} | {z['mean_response_ms']:.4f} | {z['p95_response_ms']:.4f} | {z['repeat_mean_ms'][0]:.4f} | {z['repeat_mean_ms'][1]:.4f} |")
lines+=['','下表为配对响应变化，正值表示更慢。B1按32个查询聚类，B8按4个同时到达的8查询组聚类，两轮一起保留；没有把B8的8个查询当作独立样本。B8组数少，区间不代表广泛工作负载保证。','', '| B | 比较 | 平均变化 | 配对聚类bootstrap 95%区间 |','|---|---|---:|---:|']
for B,d in s.items():
 for key,label in [('10_vs_0','旧融合 / 不预取'),('12_vs_0','top8 / 不预取'),('12_vs_10','top8 / 旧融合')]:
  v=d['comparisons'][key];lo,hi=v['paired_cluster_bootstrap_95_percent'];lines.append(f"| {B} | {label} | {v['mean_change_percent']:+.2f}% | [{lo:+.2f}%, {hi:+.2f}%] |")
lines+=['','## 读取、评分和搜索语义','', '| B | 条件 | 总读页/查询 | 需求页/查询 | 提前发起页/查询 | ready-hit/查询 | 搜索轮/查询 | 评分作业/查询 | 额外评分作业/查询 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for B,d in s.items():
 for m,z in d['modes'].items():lines.append(f"| {B} | {names[m]} | {z['pages_mean']:.2f} | {z['demand_pages_mean']:.2f} | {z['pref_reads_mean']:.2f} | {z['ready_hits_mean']:.2f} | {z['rounds_mean']:.2f} | {z['score_jobs_mean']:.2f} | {z['extra_score_jobs_mean']:.2f} |")
lines+=['','提前发起页是总读取的子集，不能把它再加到总读页上。额外评分作业是实际作业数超过每轮ceil(需求页/1024)的部分。三组逐查询需求页集合、轮次、最终答案完全一致；预取页只在成为需求后评分，没有扩大搜索候选语义。因此本实验检验的是隐藏读取等待，而非减少逻辑搜索轮次。','', '## 实际计入的服务与资源等待','', '| B | 条件 | 精确距离GPU μs/查询 | 后处理＋通知 μs/查询 | 其中CPU通知 μs/查询 | 通知次数/查询 | 可运行等待 μs/查询 | 暴露的数据等待 μs/查询 | 帧阻塞 μs/查询 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for B,d in s.items():
 for m,z in d['modes'].items():lines.append(f"| {B} | {names[m]} | {z['score_us_mean']:.2f} | {z['signal_cost_us_mean']:.2f} | {z['host_notify_us_mean']:.2f} | {z['notifications_mean']:.2f} | {z['response_parts_us']['runnable_gpu_wait']:.2f} | {z['response_parts_us']['exposed_data_wait']:.2f} | {z['frame_blocked_us_mean']:.2f} |")
lines+=['','不预取组的后处理＋通知列记0，因为它不生成信号；其普通cache-advance执行仍包含在完整服务中，未从响应中移除。帧阻塞是独立资源指标，与其他等待可能重合，不能重复相加。距离、后处理及等待只用于描述观测，不通过分项相减推算收益。','', '## 实现与成本边界','', 'top8增量摘要、精确beam边界检查、图邻接提取、并行去重、通知与原cache advance融合进已有后处理kernel；没有额外kernel启动或CPU top-k。摘要不会修改真实搜索frontier。固定轮转邻接顺序，不使用未来信息。最初单线程去重和线性展开标记读取版本仅作工程排查，保留在serial-initial与linear-rank-initial中；未作为正式性能结果。','', 'CUDA距离计算和排名/通知均在完整搜索中逐作业实测。CPU侧mapped信号读取、空轮询和候选包去重也实测，以串行host服务阶段进入事件时间线；空提取没有额外GPU通知。独立检查原始CUDA child完成时点、host服务时长及最终服务完成时点。没有从延迟中扣除任何kernel时长。','', '沿用模拟器边界：functional gather/数据物化和一般模拟器记账不计入服务；HBF/HBM是物理配置驱动的模拟，GPU及通知处理服务来自实测。报告的是这一条件下的完整co-simulation响应，不是物理HBF部署墙钟。GPU_busy_ps为历史字段，现在代表含host尾部的dispatch服务占用；纯CUDA span另有gpu_measured_span记录。','', '## 结论与范围','']
lines+=['','预算准入仍有实际开销：','', '| B | 条件 | 提议页/查询 | 因活跃预算已满被拒绝/查询 | 实际提前发起/查询 |','|---|---|---:|---:|---:|']
for B,d in s.items():
 for m in ['10','12']:
  z=d['modes'][m];lines.append(f"| {B} | {names[m]} | {z['proposed_mean']:.2f} | {z['rejected_mean']:.2f} | {z['pref_reads_mean']:.2f} |")
lines+=['','活跃页上限在准入端严格执行。当前融合提取仍可能在额度已满时产生候选，随后被拒绝；其排名和通知成本已经计入结果。这是本实现仍可改进的地方，不能把这些成本从本轮延迟中扣除，也不能把本轮负结果升级为top8规则的普遍不可能性。','']
for B,d in s.items():
 v=d['comparisons']['12_vs_0'];w=d['comparisons']['12_vs_10'];lines.append(f"- B{B}：top8相对不预取变化{v['mean_change_percent']:+.2f}%，相对旧融合变化{w['mean_change_percent']:+.2f}%。")
if all(d['comparisons']['12_vs_0']['mean_change_percent']>=0 for d in s.values()):lines+=['','本实现没有得到完整响应延迟的净收益。更多提前发起和ready-hit，并不意味着固定页预算内能消掉足够关键等待来补偿排名、通知和调度开销。该结果不证明所有top8实现或所有数据/预算均无收益；也不能把本次分项成本从响应中扣除后宣称潜在加速。']
lines+=['','本次仅32个固定验证查询、2轮、单数据集和单硬件配置，没有参数扫描；不外推为整个10k查询集的质量或性能保证。','', '## 验证与工件','', f"- {a['formal_searches']}次正式完整搜索，全部通过独立CPU精确重放与来源/候选包检查；路径和答案同语义。",f"- {a['resource_audited_queries']}条查询资源时间线，以及{a['event_host_service_checks']}个GPU/host服务批次重建通过。",'- GPU竞争守卫无外部进程；小帧池、小批次及延迟注入通过，非法源节点/页集合/commit变更被拒绝。','- summary.json、FINAL_ACCEPTANCE.json、quality-beam128.json、quality-beam256.json、GT_PROVENANCE.json提供原始汇总和质量证据。','- 完整原始日志、逐页ledger、waves、审计、源代码和二进制哈希保存在results.tgz和远端 /dev/shm/hbf-fused-top8-v23-20261207。','- 复现和语义证明见PROTOCOL.md、IMPLEMENTATION_REVIEW.md、REPRODUCE.md。']
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
