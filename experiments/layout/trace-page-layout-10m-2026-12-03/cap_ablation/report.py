from pathlib import Path
import json
P=Path(__file__).resolve().parent;D=P/'results';a=json.loads((D/'analysis.json').read_text());arms={n:json.loads((D/f'{n}_summary.json').read_text()) for n in ['old','reserved']}
s=['# 512条受影响查询上限：预算匹配消融','','## 比较定义','','相同100k训练查询、原共现初始布局、width16/L80、候选排序和接受条件；两组各50000次完整受影响查询重跑预算，均取消64次接受上限。新策略预留35000次给支持度>=2且影响>512查询的候选，随后以旧筛选填充剩余预算。预算是相同上限，实际尾数和运行成本如下；最终全100k核验单独计时。详见[冻结协议](PROTOCOL.md)。','','| 策略 | 验证查询次数 | 未用余额 | 验证交换 | 接受交换 | 验证覆盖 | 接受覆盖 | 优化秒 | 反事实秒 | 全量审计秒 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for n,o in arms.items():s.append(f'| {n} | {o["replayed"]} | {o["unused"]} | {o["evaluated"]} | {o["accepted"]} | {o["affected_unique"]} | {o["accepted_affected_unique"]} | {o["optimization_seconds"]:.2f} | {o["counterfactual_seconds"]:.2f} | {o["full_audit_seconds"]:.2f} |')
s+=['','## 被512上限排除的多查询候选','','| rank | 支持查询 | 受影响查询 | 接受 | 答案不变 | 总波次变化 | 总页数变化 | 少轮/多轮查询 |','|---|---:|---:|---|---|---:|---:|---|']
for r in arms['reserved']['decisions']:
 if r['phase']=='reserved':s.append(f'| {r["rank"]} | {r["support"]} | {r["affected"]} | {r["accepted"]} | {r["same_answers"]} | {r["delta"][1]:.0f} | {r["delta"][0]:.0f} | {r["fewer_rounds"]}/{r["more_rounds"]} |')
s+=['','## 训练集最终结果','','| 策略 | 平均页数 | 平均波次 | 平均评分 | 少轮查询 | 多轮查询 |','|---|---:|---:|---:|---:|---:|']
for n,o in arms.items():s.append(f'| {n} | {o["final_mean"][0]:.6f} | {o["final_mean"][1]:.6f} | {o["final_mean"][2]:.6f} | {o["fewer_rounds"]} | {o["more_rounds"]} |')
s+=['','## 全新独立测试','','2048校准+4096测试，字节哈希排除所有此前训练/验证/测试查询。以下为校准选择的实际配置，不强行称不同召回为等质。','','| 布局 | L | 测试召回 | 页数 | 波次 | 评分 |','|---|---:|---:|---:|---:|---:|']
for r in a['selected_test']:s.append(f'| {r["layout"]} | {r["L"]} | {r["recall"]:.7f} | {r["pages"]:.5f} | {r["rounds"]:.6f} | {r["scored"]:.5f} |')
s+=['','95%召回处相邻L插值（回顾性比较，不是实测单一配置）：','','| 布局 | 页数 | 波次 | 评分 |','|---|---:|---:|---:|']
for n,r in a['points'].items():s.append(f'| {n} | {r["pages"]:.5f} | {r["rounds"]:.6f} | {r["scored"]:.5f} |')
s+=['','| 比较 | 页数变化 [95% CI] | 波次变化 [95% CI] |','|---|---|---|']
for n,r in a['comparisons'].items():
 vals=[]
 for k in ['pages','rounds']:
  z=r[k];l,h=z['relative_ci95'];vals.append(f'{z["relative_change"]*100:+.5f}% [{l*100:+.5f}%, {h*100:+.5f}%]')
 s.append('| '+n+' | '+' | '.join(vals)+' |')
s+=['','## 固定L：预留策略相对旧筛选','','| L | 答案变化查询 | 召回变化 | 少轮查询 | 多轮查询 | 平均波次变化 |','|---|---:|---:|---:|---:|---:|']
for r in a['sameL_reserved_vs_old']:s.append(f'| {r["L"]} | {r["changed_answers"]} | {r["recall_delta"]:+.7f} | {r["fewer_rounds"]} | {r["more_rounds"]} | {r["mean_stats_delta"][1]:+.7f} |')
s+=['','## 被拒绝交换的独立诊断','','diagnostic_rank0是训练提案支持度最高的交换282415↔2914603（18条提案支持），从原共现布局单独应用。它没有被优化器接受，不是第三种优化策略；新增16次评估的耗时单独记录于diagnostic.json。它的训练完整反事实已包含在预留策略34762次高支持验证中，不额外消耗训练验证预算。选择只依据训练支持度，未根据新测试结果挑选候选。详见DIAGNOSTIC_ADDENDUM.md。','','多个高支持候选共享节点2914603，因此表中的单交换节省不能相加。10个候选训练轮次下降、11个全部改变有序答案，不能据此推断召回一定下降。','','## 正确性与边界','','两组最终100k搜索逐查询核对答案、统计和触达页，接受交换仍严格保持全部训练有序答案。各交换的受影响集合由基础CSR及当前页集合覆盖精确维护。该完整核验检查了增量路由遗漏造成的状态偏差。原始输入只读，另有哈希和输出审计。','','相同查询重跑预算不等于相同CPU时间或评分工作量；两者均记录。候选排序、预算预留比例和接受条件在新测试前冻结。结果只检验当前提案器及预算下的512上限，不代表所有可能的多查询节点组合。独立查询仍来自同一归档分布；bootstrap只覆盖固定布局下查询抽样，不覆盖重新训练不确定性。','','这是功能CPU搜索的逻辑页和同步读页波次；没有物理HBF/GPU吞吐证据。评分数约3倍页数，不能视为独立成本维度。所有运行最多4个低优先级CPU线程，闲时I/O，GPU0不使用；大日志/倒排复用不复制。','','![独立召回成本曲线](heldout_curves.png)']
(P/'REPORT.md').write_text('\n'.join(s)+'\n')
