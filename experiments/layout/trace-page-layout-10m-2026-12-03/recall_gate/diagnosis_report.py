from pathlib import Path
import json
P=Path(__file__).resolve().parent;o=json.loads((P/'results/diagnosis.json').read_text());s=['# 11个被拒绝交换的逐查询召回诊断','','每个交换独立应用于原共现布局，width16/L80。hits是命中精确top10的个数，recall@10=hits/10。查询ID是固定100k训练数组的行号。未改变答案集合的查询召回必然不变；对23条集合发生变化的唯一查询做10M全库精确检索。各候选的收益不可相加。','','| rank | 交换节点 | 支持度 | 影响查询 | 召回升/降 | 净命中变化 | 总轮次变化 | 总页数变化 |','|---|---|---:|---:|---|---:|---:|---:|']
for r in o['candidates']:s.append(f'| {r["rank"]} | {r["a"]} ↔ {r["b"]} | {r["support"]} | {r["affected"]} | {r["improved_queries"]}/{r["worsened_queries"]} | {r["delta_hits"]:+d} | {r["delta_rounds"]:+.0f} | {r["delta_pages"]:+.0f} |')
for r in o['candidates']:
 s += ['',f'## rank {r["rank"]}: {r["a"]} ↔ {r["b"]}','','| query | 原hits | 交换后hits | 页数变化 | 轮次变化 |','|---|---:|---:|---:|---:|']
 for v in r['changes']:s.append(f'| {v["query"]} | {v["before_hits"]} | {v["after_hits"]} | {v["delta_pages"]:+.0f} | {v["delta_rounds"]:+.0f} |')
s+=['','## 解读','','rank0/1/4/5/6均让46232从9→10、82794从8→9；原有序答案门槛错误地将这些质量改善也拒绝。82794同时多走2轮，说明质量改善与单查询成本并不总是同向。','','rank2减少141轮却让87242从10→2，净少6个命中；rank3有严重退化16636的10→0和4841的10→3，并增加总轮次；rank25牺牲649与57030各一个命中换取成本下降。这三者不能当作无损加速。','','rank7/8/11存在查询之间的质量得失，总命中仍增加；是否允许这种交换必须显式定义质量与长尾约束。rank8/11的49901答案集合变化但hits仍为3，说明答案不同也不等于召回不同。','','所有逐查询旧/新答案及对应ID均保存在results/diagnosis.json和diagnostic_rank*.npz。',f'诊断成本：{o["full_replays"]}次完整查询重跑，{o["seconds"]:.2f}秒；GT构建{o["gt_build_seconds"]:.2f}秒、精确搜索{o["gt_seconds"]:.2f}秒均已包含。该共享诊断与每组50000次优化验证预算分开报告。']
(P/'DIAGNOSIS.md').write_text('\n'.join(s)+'\n')
