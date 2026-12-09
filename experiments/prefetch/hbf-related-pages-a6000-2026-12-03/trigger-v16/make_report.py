import json,statistics,collections
from pathlib import Path
p=Path(__file__).resolve().parent;s=json.loads((p/'summary.json').read_text())
a=json.loads((p/'audit-full-b8-r0-full-b8-r1-full-b1-r0-full-b1-r1.json').read_text())['cases']
names={0:'不预取',3:'原 naive + 搭批',4:'top10 进展门控',5:'未展开前沿父节点预测'}
lines=['# v16：预取触发和已知前沿预测完整搜索对照','',
'本轮只测试两个事前冻结的机制，未扫阈值或 k。A6000 GPU1 上测量 GPU 计算及控制，原 HBF/HBM 事件模拟器处理读取、排队、可见性和重叠；这些是模拟器完整搜索 response latency，不是真实 HBF 硬件延迟。', '',
'10M T2I、200D FP32 inner product、degree64、每4KiB页3条完整向量及邻居记录、beam128/width64、HBF sense20us、原设备参数。每组32个历史查询×2次；B8同时到达，报告每查询完成时间，未把批次时间除8。使用已审计的同一 GT；这些查询已被前轮诊断，不是新的外部留出集。','',
'## 完整搜索结果','',
'|B|规则|平均 response ms|相对无预取|读取页/查询|轮次|距离计算 ms|合并 ms|控制 ms|Recall@10|',
'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for z in s:
 base=next(x for x in s if x['B']==z['B'] and x['mode']==0)
 lines.append(f"|{z['B']}|{names[z['mode']]}|{z['mean_latency_ms']:.4f}|{(z['latency_ps']/base['latency_ps']-1)*100:+.2f}%|{z['pages']:.2f}|{z['rounds']:.4f}|{z['score_ps']/1e9:.4f}|{z['merge_ps']/1e9:.4f}|{z['control_ps']/1e9:.4f}|{z['recall']*100:.4f}%|")
lines += ['', 'score/merge/control 是每查询所参与任务的计时归属；B8共享任务与HBF重叠，不可把这些列相加当作完整response latency。','', '## 预取活动和实际展开','', '|B|规则|提议页|实际预取读取|提交额外评分页|后来展开的额外页|两次平均 ms|', '|---|---|---:|---:|---:|---:|---|']
for z in s:
 aa=[x for x in a if x['B']==z['B'] and x['mode']==z['mode']]
 use=statistics.mean(x['speculative_pages_later_expanded'] for x in aa)
 lines.append(f"|{z['B']}|{names[z['mode']]}|{z['proposed']:.2f}|{z['pref_reads']:.2f}|{z['spec_committed']:.2f}|{use:.2f}|{z['rep_latency_ms'][0]:.4f}, {z['rep_latency_ms'][1]:.4f}|")
lines += ['', 'pref_reads 按请求来源计数，包含需求化后才发出的请求；promoted 不等于真正的提前命中。后来展开也不等于缩短关键链。', '',
'## 规则与因果边界', '',
'- mode4：本轮best chosen parent位于当前已提交top10时，沿用原top-parent1目录选页；否则不提议。门控在已有kernel内，无额外launch，不改变终止条件。只表征“还有高排名未展开节点”，不证明未来答案仍未齐备。',
'- mode5：本轮64个父节点选完后，从已提交frontier选最优的未展开节点，读取其邻居所在的未见页。已知节点的邻居记录已经缓存，地址合法可得；不把该父节点标记为展开。它仍是提前评分的推测探索，不是保持baseline轨迹的transport-only prefetch。',
'- 两种机制都最多64页/波次，沿用64未提交推测页预算、需求优先、ready-only搭批、终止取消和已发出请求drain。未加入PQ或免费读取候选精确分数。', '',
'## 正确性与证据', '',
'所有512次正式搜索均做CPU精确FP32重放：核对完整需求页与提议集合、提交可见性、CPU top128演进及最终top10。没有导出逐轮GPU完整128key进行逐项比较。最小B1/B8还验证恶意修改提交页能被拒绝。事件ledger覆盖每配置首个burst，审核读取→HBM可见→评分→提交→导航与资源守恒；不声称每个burst均有完整事件ledger。无预取的最终ID、页数、轮次、波次hash须与v15一致。', '',
'GPU_busy/控制占用是适配器计时的任务区间，包含控制路径成本，不是硬件SM利用率，不能据此声称A6000算力已经饱和。', '', '调研、迁移限制和后续机制见 RESEARCH.md；原始逐查询结果、波次、首burst ledger、guard日志及模型/数据哈希随目录保存。']
(p/'REPORT.md').write_text('\n'.join(lines)+'\n')
