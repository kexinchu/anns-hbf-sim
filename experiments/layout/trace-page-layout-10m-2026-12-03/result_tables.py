import json
from pathlib import Path
P=Path(__file__).resolve().parent;F=P/'results'/'followup';a=json.loads((F/'analysis.json').read_text());audit=json.loads((F/'output_audit.json').read_text());gt=json.loads((F/'independent_gt.json').read_text())
lines=['## 新独立测试：实际参数点','', '| 布局/策略 | 校准选定L | 测试Recall@10 | 页/查询 | 读页波次/查询 | 评分/查询 |','|---|---:|---:|---:|---:|---:|']
for r in a['selected_test']:lines.append(f"| {r['layout']} | {r['L']} | {100*r['recall']:.3f}% | {r['pages']:.2f} | {r['rounds']:.3f} | {r['scored']:.2f} |")
lines+=['','上述实际召回并不相同。以下表格固定到95%召回，但属于邻近参数点的回顾性线性插值，不是上述单一配置的实测结果。','','## Recall@10=95% 的曲线比较','','| 策略 | 页/查询 | 波次/查询 | 精确评分/查询 | 附带页内评分/查询 | 相邻L | 高L混合权重 |','|---|---:|---:|---:|---:|---|---:|']
for name,r in a['points'].items():lines.append(f"| {name} | {r['pages']:.2f} | {r['rounds']:.3f} | {r['scored']:.2f} | {r['extras']:.2f} | {r['low_L']}/{r['high_L']} | {r['high_weight']:.4f} |")
lines+=['','配对查询 bootstrap 2000次，每次重新求95%交点，保留跨方案同一查询的相关性；只反映固定训练布局下测试查询抽样的不确定性，不包含训练重采样、不同图种子或真实硬件运行波动。','','| 比较（前者相对后者） | 读页变化 [95% CI] | 波次变化 [95% CI] | 评分变化 [95% CI] |','|---|---:|---:|---:|']
for name,r in a['comparisons'].items():
 vals=[]
 for k in ['pages','rounds','scored']:
  m=r[k];lo,hi=m['relative_ci95'];vals.append(f"{100*m['relative_change']:+.2f}% [{100*lo:+.2f}%, {100*hi:+.2f}%]")
 lines.append('| '+name+' | '+' | '.join(vals)+' |')
lines+=['',f"Bootstrap 未形成共同质量交点的重采样：{a['bootstrap_failures']}/2000。",'',f"输出审计通过：{len(audit['files'])} 个逐查询文件；最大理论单查询页缓存 {audit['max_page_cache_bytes']/1024**2:.2f} MiB。所有已测配置都可由相同的256MiB/查询缓存预算容纳，因此本实验无淘汰重读；这不等于批量部署已经满足总HBM预算。新增4个查询的独立FP64全库复核，top10重合数为 {gt['top10_overlap']}。",'', '![召回成本曲线](recall_cost_curves.png)','', '完整结果见 `results/followup/analysis.json`、`final.json`、`wide.json`，逐查询 `.npz` 与代码、协议一并保留。']
(P/'RESULT_TABLES.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:12]))
