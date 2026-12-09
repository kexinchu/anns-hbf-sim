from pathlib import Path
import json
P=Path(__file__).resolve().parent;D=P/'results';a=json.loads((D/'analysis.json').read_text());ev=json.loads((D/'evaluation.json').read_text());arms={n:json.loads((D/f'{n}_summary.json').read_text()) for n in ['old','reserved']};diag=json.loads((D/'diagnosis.json').read_text());labels={'graph_bnp':'图布局','train_paths':'原共现','exact_old':'答案门槛＋旧筛选','exact_reserved':'答案门槛＋预留','old':'召回门槛＋旧筛选','reserved':'召回门槛＋预留'}
s=['# 召回约束布局优化：100k训练、预算匹配与独立测试','','## 诊断与训练目标','','[11个候选的逐查询诊断](DIAGNOSIS.md)给出所有23条改变答案集合的训练查询、原新命中数及成本差异。5个候选只改善召回，3个存在小幅得失但净改善，3个净损失质量；不能把答案不同一概当成质量下降，也不能把减少轮次一概当成有效收益。','','训练固定width16,L80，命中数定义为与10M全库精确top10的交集。每次交换要求受影响查询总命中不减少；任何查询相对原始布局最多损失1个命中；总轮次严格下降；页数/评分不超过当前总量1.05倍。1-hit单查询上限是显式设计选择，非最优性结论。未改变答案集合的查询质量变化严格为0，无需重复穷举其GT；改变集合的查询使用全库精确GT。没有以代理距离或原搜索答案充当GT。','','两组同一100k查询、原共现初始布局和既有候选排序，各50000次完整受影响查询重跑预算；旧筛选只验证影响<=512者，预留策略先分配35000次给支持>=2且影响>512的候选，再以旧筛选填充。每次根据当前布局闭环搜索，非独立收益相加。详见[冻结协议](PROTOCOL.md)。','','## 优化预算与成本','','| 策略 | 验证查询 | 未用预算 | 验证/接受交换 | 验证覆盖 | 接受覆盖 | 优化秒 | 其中反事实秒 | 其中质量检查秒 | 全100k核验秒 |','|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
for n,o in arms.items():s.append(f'| {labels[n]} | {o["replayed"]} | {o["unused"]} | {o["evaluated"]}/{o["accepted"]} | {o["affected_unique"]} | {o["accepted_affected_unique"]} | {o["optimization_seconds"]:.2f} | {o["counterfactual_seconds"]:.2f} | {o["quality_check_seconds"]:.2f} | {o["full_audit_seconds"]:.2f} |')
s+=['','GT缓存跨候选和两组共享，避免重复精确检索；实际GT新查询量和时间单列，不能将墙钟差异解释为固有算法加速。上轮轨迹/CSR/候选复用成本不重复计入。共享11候选诊断34762次完整重跑，与每组50000次优化预算分开报告。最终100k完整核验也不计入提案预算，但计入成本。','','## 训练集最终质量与成本','','| 策略 | 平均页数 | 平均轮次 | 平均评分 | 净正确命中变化 | 召回升/降查询 | 召回变化百分点 | 少轮/多轮查询 |','|---|---:|---:|---:|---:|---|---:|---|']
for n,o in arms.items():s.append(f'| {labels[n]} | {o["final_mean"][0]:.5f} | {o["final_mean"][1]:.5f} | {o["final_mean"][2]:.5f} | {o["training_delta_hits"]:+d} | {o["training_recall_up"]}/{o["training_recall_down"]} | {100*o["training_mean_recall_delta"]:+.6f} | {o["fewer_rounds"]}/{o["more_rounds"]} |')
s+=['','总体召回变化是精确差值：未改变集合的查询差值为零，其余有全库GT；没有为全部100k计算绝对召回，因此不报告未知的训练绝对召回。','','## 接受的高支持候选','','| rank | 节点交换 | 当前影响查询 | 净命中变化 | 总波次变化 | 接受 |','|---|---|---:|---:|---:|---|']
for r in arms['reserved']['decisions']:
 if r['phase']=='reserved':s.append(f'| {r["rank"]} | {r["a"]} ↔ {r["b"]} | {r["affected"]} | {r["delta_hits"]:+d} | {r["delta"][1]:+.0f} | {r["accepted"]} |')
s+=['','## 新独立查询：实际配置','','从归档查询重新采样seed20261217，2048校准/4096测试，字节哈希排除100k训练与所有此前查询。布局冻结后才运行新查询。旧答案门槛的两份冻结布局也在同一新测试集评估，区分质量门槛和候选策略的作用。','','| 布局 | 校准选L | 实际测试召回 | 页数 | 轮次 | 评分 |','|---|---:|---:|---:|---:|---:|']
for r in a['selected_test']:s.append(f'| {labels[r["layout"]]} | {r["L"]} | {r["recall"]*100:.5f}% | {r["pages"]:.5f} | {r["rounds"]:.6f} | {r["scored"]:.5f} |')
s+=['','## 95%召回匹配比较','','相邻L线性插值，属于回顾性成本曲线比较，不是实测单一部署配置。2000次配对查询bootstrap重新计算交点；只反映固定布局的测试采样不确定性，不反映训练或参数选择的不确定性。','','| 布局 | 页数 | 轮次 | 评分 |','|---|---:|---:|---:|']
for n,r in a['points'].items():s.append(f'| {labels[n]} | {r["pages"]:.5f} | {r["rounds"]:.6f} | {r["scored"]:.5f} |')
s+=['','| 比较 | 页数变化 [95% CI] | 波次变化 [95% CI] |','|---|---|---|']
for n,r in a['comparisons'].items():
 vals=[]
 for k in ['pages','rounds']:
  z=r[k];l,h=z['relative_ci95'];vals.append(f'{100*z["relative_change"]:+.5f}% [{100*l:+.5f}%, {100*h:+.5f}%]')
 s.append('| '+n+' | '+' | '.join(vals)+' |')
s+=['','## 固定L质量和轮次变化','','完整测试查询ID、源文件行号和变化在results/analysis.json的per_query_comparisons字段。下面L80只作实际搜索参数对照，若召回不同不称为同召回加速。','','| 比较 | 召回升/降查询 | 净正确命中 | 少轮/多轮查询 | 平均轮次变化 |','|---|---|---:|---|---:|']
for n,rs in a['per_query_comparisons'].items():
 r=next(r for r in rs if r['L']==80);s.append(f'| {n} | {r["recall_up"]}/{r["recall_down"]} | {r["delta_hits"]:+d} | {r["fewer_rounds"]}/{r["more_rounds"]} | {r["mean_stats_delta"][1]:+.7f} |')
s+=['','## 正确性与边界','','每组最终100k答案、计数和触达页逐查询核对增量状态；从最终答案与原答案重新计算累计召回差值并核对质量账本。正负训练例46232/82794/16636/4841使用独立FP64全库复核；新评估另复核4条查询。原向量/图哈希及96份评估输出合法性和计数检查。抽样复核不是浮点排序的形式化证明。','','所有训练和诊断GT使用CPU；最多4个低优先级线程、闲时I/O、串行任务锁。输出直接写私有内存盘并持久归档本地，不占用已满系统盘、不停止或修改其他任务。独立评估GT仅使用无其他任务的GPU1并逐块检查，GPU0未使用。','','结果是CPU功能搜索的逻辑页数及同步读页波次，没有实测HBF吞吐或原生GPU加速证据。查询冷启动且读一次缓存，评分约3倍页数；归档查询来源未额外认证。当前结论受既有提案器、单交换、预算和1-hit长尾门槛限制。','','![独立召回成本曲线](heldout_curves.png)']
(P/'REPORT.md').write_text('\n'.join(s)+'\n')
