from pathlib import Path
import json
p=Path(__file__).resolve().parent;j=json.loads((p/'summary.json').read_text());s=j['summary'];modes=(0,6,8,9,10);names={0:'不预取',6:'v17触发＋全局需求优先',8:'仅融合触发/稀疏通知',9:'仅按查询仲裁',10:'两项组合'}
a=['# v18 完整搜索：融合信号与预取仲裁','', '同一10M T2I、200D FP32、degree64、beam128/width64、4KiB页；A6000实测GPU服务＋原HBF/HBM离散事件模拟，HBF20μs、8192帧、每查询64个预测页、1024页需求评分批次。32个历史查询×2重复×B1/B8×5组，共640条完整搜索。B8为同时到达8查询的平均个体响应，非批次耗时除以8。','', '## 完整响应与工作量','', '| B | 版本 | 平均 ms | p95 ms | Recall@10 | 物理页/query | 轮数 | 距离内核 μs/query |','|---|---|---:|---:|---:|---:|---:|---:|']
for B in (1,8):
 for m in modes:
  x=s[f'B{B}_m{m}'];a.append(f'| {B} | {names[m]} | {x["latency_ps"]/1e9:.4f} | {x["p95_ms"]:.4f} | {x["recall"]:.6f} | {x["pages"]:.2f} | {x["rounds"]:.3f} | {x["score_ps"]/1e6:.2f} |')
a+=['','所有数值来自对应版本真实执行的完整协同模拟，不是从旧延迟扣除局部开销。GPU距离服务可能重叠，不能把分项相加当响应。','', '## 两项优化的独立效应','', '下表是已跑完整搜索之间的配对差，负数表示更快。区间按共同到达组聚类（B1为32组，B8为4组）、对两次重复取均值后bootstrap；不覆盖长期硬件漂移或新查询分布。','', '| B | 对比 | 延迟差 ms | 95%区间 ms |','|---|---|---:|---|']
labels={'signal_only':'融合 vs v17','admission_only':'仲裁 vs v17','admission_after_fusion':'组合 vs 仅融合','fusion_after_admission':'组合 vs 仅仲裁','interaction':'交互效应','fused_vs_none':'仅融合 vs 不预取','both_vs_none':'组合 vs 不预取'}
for B in (1,8):
 for k,label in labels.items():
  c=j['contrasts'][f'B{B}_{k}'];lo,hi=c['arrival_group_CI95_ms'];a.append(f'| {B} | {label} | {c["delta_ms"]:+.4f} | [{lo:+.4f}, {hi:+.4f}] |')
a+=['','B1仲裁是负对照：没有其他查询可让行；fair_grants应为0，小幅时延差不能算调度收益。','', '## 成本与发起机会','', '| B | 版本 | 评分批次 | 非距离服务 μs | 主机通知数 | 排队转需求 | 提前提交页 | 需求时已就绪 | 跨查询让行次数 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for B in (1,8):
 for m in modes[1:]:
  x=s[f'B{B}_m{m}'];a.append(f'| {B} | {names[m]} | {x["signals"]:.2f} | {x["signal_cost_ps"]/1e6:.2f} | {x["notifications"]:.2f} | {x["queued_promotions"]:.2f} | {x["phys_spec_reads"]:.2f} | {x["ready_hits"]:.2f} | {x["fair_grants"]:.2f} |')
a+=['','非距离服务包含必要缓存推进＋信号归约/邻居提取/通知，不能全部归为相对不预取的增量。融合版无新候选页时不写主机邮箱；有候选但因预算满而全部被拒绝的通知没有被免除。提前提交表示在需求出现前提交给HBF模型，仍可能在设备内部排队。','', '## 搜索语义与实现','', '- 融合到已有缓存推进kernel，保留距离kernel和浮点归约顺序。序列号放在设备内存，只在非空结果时发布至映射主机内存。消费时仍等待已有CUDA完成事件；没有空信号DMA、主机邮箱清零或免费的设备结果审计复制。','- 仲裁按查询轮转，查询内部需求优先。只有该查询没有待提交需求时，预取才能用其轮次；不增加8192帧或64页/query预算。','- 需求波次完整评分后才合并、再导航；运输预取不提前评分或改候选池。每条搜索的结果IDs、需求集合/波次hash、距离计算数量和终止轮次必须与基线一致。','- 通知/仲裁改变到达顺序，可改变评分批次划分和预测集合。因此2×2测试是在线策略组合的真实效应，不是固定预测集合的理想时点重放。','', '## 正确性与范围','', '640条独立CPU搜索与信号重放；20份正式首burst事件账本；迟到读取、小缓存、错预取回收、B8小缓存压力；伪造源节点/后继页/合并输入的负测试。模型、实际使用的数据前缀和图重新做哈希核对。','', '保持原模拟器边界：功能性gather、参数准备和主机事件/队列记账不作为目标服务时间；新GPU成本实测，新的CPU队列仲裁没有单独标定为生产软件服务。结果是该模型中的完整响应，不能直接称实际HBF硬件部署延迟或稳态吞吐。压力测试参数不进入正式平均值。','', '## 可复核材料','', 'PROTOCOL.md固定实验规则；previous-queue-diagnosis.json为旧B8排队原因；queue-diagnosis.json为新版本首burst提交时点；summary.json含重复均值、分项和配对区间；FINAL_ACCEPTANCE.json为验收；原始jsonl和源码一并保留。','']
(p/'REPORT.md').write_text('\n'.join(a))
