import json
from pathlib import Path
p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text());old=json.loads((p.parent/'policy-v12'/'summary.json').read_text())
a={r['policy']:r for r in old['validation']};b={r['policy']:r for r in s['validation']}
lines=['# 预取选页、预算与同语义融合：实验结论','', '2026-12-06。实验范围：10M T2I、FP32精确页评分、beam128/width64、B8同时到达、同一HBF/HBM事件模型、同一A6000，读算重叠开启。主指标为单查询完成时间减到达时间；不含凑batch延迟。','', '先在8个调参查询上比较10种规则，包括每页固定1页、整轮32/128页图投票、父节点排名加权、早期或按需求量缩放预算、仅从最前1/4个父节点生成候选。锁定两个候选后，在32个与本轮调参集不重叠的查询上逆序重复两次（来自历史实验已使用过的查询池）。随后发现可消除的kernel边界，对已选的最前1父节点规则做同语义融合，并在相同验证集上复验；此复验是实现优化，不是新一轮独立策略验证。','', '## 配对B8结果','', '|实现/规则|匹配的不预取基线ms|候选平均响应ms|相对延迟变化|Recall@10|额外页/查询|轮次/查询|','|---|---:|---:|---:|---:|---:|---:|']
for label,r,base in [('原逐需求页加1页',a[1],a[0]),('最前1父节点，融合前',a[8],a[0]),('最前4父节点，融合前',a[9],a[0]),('最前1父节点，融合后',b[8],b[0])]:
 lines.append(f"|{label}|{base['mean_response_ms']:.4f}|{r['mean_response_ms']:.4f}|{(r['mean_response_ms']/base['mean_response_ms']-1)*100:+.2f}%|{r['recall']:.2%}|{r['extra_pages']:.2f}|{r['rounds']:.4f}|")
lines+=['', '以上候选均通过recall>=95%门槛。所有策略固定beam/width，没有各自调到恰好95%；这些不是95%处各策略的最优性能曲线。每行均与同实现、同查询、同重复次序的基线比较。','', '## 融合后两次重复','', '|重复|不预取平均响应ms|候选平均响应ms|延迟变化|','|---|---:|---:|---:|']
for rep,rs in s['by_repeat'].items():
 d={r['policy']:r for r in rs};x=d[0]['mean_response_ms'];y=d[8]['mean_response_ms'];lines.append(f'|{int(rep)+1}|{x:.4f}|{y:.4f}|{(y/x-1)*100:+.2f}%|')
lines+=['', '## 分项与结构','', '|融合后规则|整批完成ms|总读页/查询|轮次|距离评分服务ms|合并服务ms|控制服务ms|','|---|---:|---:|---:|---:|---:|---:|']
for k in [0,8]:
 r=b[k];lines.append(f"|{'不预取' if k==0 else '最前1父节点'}|{r['batch_ms']:.4f}|{r['pages']:.2f}|{r['rounds']:.4f}|{r['score_ms']:.4f}|{r['merge_ms']:.4f}|{r['control_ms']:.4f}|")
lines+=['', '分项是每查询参与服务的测量，跨查询可能重叠，不能相加得到响应。整体响应来自模拟器实际事件完成时间。','', '## B1补充（8个查询，一次测量）','', '|规则|平均响应ms|Recall@10|读页数|轮次|','|---|---:|---:|---:|---:|']
for r in s['b1']:lines.append(f"|{'不预取' if r['policy']==0 else '最前1父节点'}|{r['mean_response_ms']:.4f}|{r['recall']:.2%}|{r['pages']:.2f}|{r['rounds']:.3f}|")
lines+=['', '## 分析','', f"1. 选择与预算确实重要。额外读页由原规则的{a[1]['extra_pages']:.1f}降到{a[8]['extra_pages']:.1f}；在各自路径中后来被图边引用的预取页比例由{a[1]['pref_later_reference_fraction']:.1%}升到{a[8]['pref_later_reference_fraction']:.1%}。这不是证明省掉了同样比例的读页，因为策略已改变路径。",f"2. 依赖链缩短有限。不预取{a[0]['rounds']:.3f}轮，最前1父节点{a[8]['rounds']:.3f}轮；总读页从{a[0]['pages']:.1f}到{a[8]['pages']:.1f}。预取会命中将来有关联的数据，并不自动消除整轮等待。", '3. 选页计算不是免费。调参中的全局投票/加权规则增加了GPU控制服务；无需全局排序的规则更接近基线。融合试验又消除了两个可避免的kernel边界，且逐查询语义保持不变。具体是否改善以配对表为准，不能把微观kernel减少当作净性能收益。','4. 当前所有实现仍等整轮额外页读完、评分、合并后再前进。它们是有屏障的推测扩展。本次没有隔离或测量不阻塞需求路径的纯数据预取、取消规则或按就绪数据分批推进。若继续，应把这些执行语义与选页质量分开对照，而不是仅扩大k。','', '## 证据与局限','', '十规则CPU独立完整搜索审计通过；融合版128条B8测量与融合前逐查询答案、recall、读页/需求页数、轮次、所有波次页面指纹、引用与展开计数完全一致。第二次重复的第一批事件日志独立校验读→就绪→评分→合并→导航、共享GPU资源、8192帧守恒和重叠积分。数据、GT和物理模型源码/库及配置哈希保持一致。','', 'GPU kernel与控制调用实测；HBF/HBM读写由事件模型驱动，沿用20us sense等参数。模拟器数据物化和参数准备不作为硬件服务计时；没有实体HBF并发DMA对GPU的争用测量。样本有限、单数据集、固定beam/width，不能证明所有预取方法无效，也没有建立最优策略或新颖性。','', '原十规则详细结果：[policy-v12/REPORT.md](../policy-v12/REPORT.md)。本目录保留原始jsonl、源代码、checks.json、audit.json、event-audit.json、provenance.json与SAME_MODEL_AND_DATA.json。']
(p/'REPORT.md').write_text('\n'.join(lines)+'\n')
# Prefer the follow-up tightly paired result; retain the unstable earlier runs.
paired=json.loads((p/'paired-summary.json').read_text());d={r['policy']:r for r in paired['validation']}
x=d[0];y=d[8]
block=['## 交错配对复验：主要判别结果','', '由于上面融合后的两次原始基线均值波动较大，原始合并均值不能作为稳定加速证据。追加复验不改后端或策略；每个B8批次紧邻运行基线与候选，按批交替顺序，第二遍反转。每遍先在查询48–55上完整预热两种策略，预热输出单列，不混入测量。模型缓存每批仍重置。','', '|规则|平均单查询响应ms|整批完成ms|Recall@10|读页数|轮次|控制服务ms/查询|','|---|---:|---:|---:|---:|---:|---:|']
for k in (0,8):
 r=d[k];block.append(f"|{'不预取' if k==0 else '融合后最前1父节点'}|{r['mean_response_ms']:.4f}|{r['batch_ms']:.4f}|{r['recall']:.2%}|{r['pages']:.2f}|{r['rounds']:.4f}|{r['control_ms']:.4f}|")
block+=['',f"配对合并结果：候选延迟变化{(y['mean_response_ms']/x['mean_response_ms']-1)*100:+.2f}%。",'', '|重复|基线ms|候选ms|延迟变化|','|---|---:|---:|---:|']
for rep,rs in paired['by_repeat'].items():
 dd={r['policy']:r for r in rs};xx=dd[0]['mean_response_ms'];yy=dd[8]['mean_response_ms'];block.append(f'|{int(rep)+1}|{xx:.4f}|{yy:.4f}|{(yy/xx-1)*100:+.2f}%|')
block+=['', '这组复验未获得净加速。相比原始大预算规则，选择/预算与融合显著降低了负面开销，但当前依赖轮次缩短不足。这里没有把两次原始数据中受基线波动影响的表观加速当成方法收益。','']
body=(p/'REPORT.md').read_text().replace('## 配对B8结果','## 第一阶段与原始融合重复（含基线波动）')
body=body.replace('## 分项与结构','\n'.join(block)+'\n## 分项与结构')
body=body.replace('## 第一阶段与原始融合重复',f"**主要结果：交错配对中，不预取{x['mean_response_ms']:.3f}ms，融合后的轻量预取{y['mean_response_ms']:.3f}ms；仍慢{(y['mean_response_ms']/x['mean_response_ms']-1)*100:.1f}%，未获得稳定净收益。**\n\n## 第一阶段与原始融合重复",1)
body+='\n本轮40个调参与验证查询另做10M全库FP32穷举、top20 FP64复排GT核验，见ground_truth_audit.json。交错复验全部128条搜索与原v12逐查询答案及波次指纹一致，见paired-summary.json。\n'
(p/'REPORT.md').write_text(body)
