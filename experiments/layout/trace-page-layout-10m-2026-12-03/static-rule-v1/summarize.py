from pathlib import Path
import json
D=Path(__file__).resolve().parent;R=D/'results';a=json.loads((R/'analysis.json').read_text());b=json.loads((R/'build_summary.json').read_text());ev=json.loads((R/'evaluation.json').read_text());au=json.loads((R/'audit.json').read_text());names=dict(graph_bnp='图布局',train_paths='原共现布局',local='局部内积布局',rule='静态规则R0-16')
s='''# 静态局部覆盖与互补出口：10M索引构建与验证

本轮构建完整10M页映射索引，原FP32向量及degree64图保持不变，每逻辑4KiB页3个记录，width16。R0-16不使用任何训练查询、轨迹标签或测试信息。它是有界候选版本，不是穷举两跳的R0。

## 冻结实现

按节点ID选择未分配锚点a，选未分配出邻居中内积最高者b为局部伙伴，次高者d为局部填充基线。以a所有有效出邻居中的最小内积为tau。候选c为a邻接表位置0/16/32/48分别对应节点的邻接表位置0/16/32/48，去重后最多16个；邻接存储顺序不被假定为距离顺序。

仅考虑尚未分配且IP(a,c)>=tau的候选。U(c)计数满足IP(a,w)>=tau且未被N(a)∪N(b)∪{a,b,c}覆盖的c出邻居。只有U(c)>U(d)时换入，候选间按U、入口内积、节点ID排序。无d时空槽U=0；无合格候选时保留d；不足3个记录时用最小未分配ID填充。所有节点唯一放置，不新增图边、不复制向量。

局部内积对照使用完全相同的a/b/d和填充规则，但不考察出口。原graph_bnp对照按邻接存储顺序打包；train_paths为既有100k训练的共现布局。布局成员变化会继续影响后续锚点，因此比较的是整个构建过程，不是互不干扰的单页替换。

## 构建成本及实际应用范围

| 布局 | 构建秒数 | 局部伙伴页 | 检查出口候选 | 通过相关性条件 | 换入出口的页 | 填充槽位 | 内积计算次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for row in b['rows']:
 t=row['stats'];s+=f"| {names[row['layout']]} | {row['seconds']:.3f} | {t['local_pairs']} | {t['candidates']} | {t['qualified']} | {t['exit_pages']} | {t['fallback_slots']} | {t['dot_products']} |\n"
s+=f"\n峰值构建RSS {b['peak_rss_kib']/1024**2:.3f}GiB。两种新布局最终位置不同的节点{au['changed_positions']}，对应页号{au['changed_page_ids']}；它包含后续贪心分配传播，不能等同于直接换入出口次数。每个布局文件包含10M uint32 perm+inv，约80MB；大向量图数据未复制。\n"
s+='''
## 新查询评估

2048校准+4096测试，seed20261210，从归档query.test.8M抽样，按字节哈希排除已记录的100k训练、原验证/测试、followup以及上一轮6144查询。原始查询语义分布未重新认证。布局先冻结，测试不用于规则或阈值选择。GT为实际前10M的穷举内积，另有4条FP64穷举核验。

L=48/64/80/96/112/128/160/192。校准选择达到95%召回且平均读页最低的L。以下是该参数下的实际测试结果，召回不严格一致：

| 布局 | L | 测试召回 | 页数 | 轮次 | 精确评分 |
|---|---:|---:|---:|---:|---:|
'''
for r in a['selected_test']:s+=f"| {names[r['layout']]} | {r['L']} | {100*r['recall']:.5f}% | {r['pages']:.3f} | {r['rounds']:.5f} | {r['scored']:.3f} |\n"
s+='''
## 同召回曲线比较

95%处相邻L插值，属于回顾性曲线比较，不是单个实测部署设置。2000次配对查询bootstrap，每次重新求曲线交点；区间仅包含固定布局下查询抽样不确定性。

| 布局 | 页数 | 轮次 | 精确评分 |
|---|---:|---:|---:|
'''
for name,r in a['points'].items():s+=f"| {names[name]} | {r['pages']:.3f} | {r['rounds']:.5f} | {r['scored']:.3f} |\n"
s+='\n| 比较 | 页数变化及95%区间 | 轮次变化及95%区间 |\n|---|---|---|\n'
for name,r in a['comparisons'].items():
 s+='| '+name+' | '
 for k in ['pages','rounds']:
  t=r[k];s+=f"{100*t['relative_change']:+.3f}% [{100*t['relative_ci95'][0]:+.3f}%, {100*t['relative_ci95'][1]:+.3f}%] | "
 s+='\n'
s+=f'''\n## 正确性与证据边界

12组独立Python/C++小图构建对照通过，两个完整置换及逆置换通过；真实图前64页也分别通过独立Python构建复核。4种布局关闭页内额外候选时64条查询有序答案一致。全部64个逐查询结果文件通过合法性/读页字节/评分计数检查，原图及前10M向量哈希保持不变。独立评估流程{ev['total_seconds']:.2f}秒。

这是现有CPU功能引擎的完整闭环搜索和逻辑读页计数，没有实现原生GPU CAGRA搜索核或真实HBF物理页面读写。原数组物理位置不变，通过perm/inv映射模拟布局；已构建可导出物理记录的页映射索引，未声称已生成物理HBF镜像。总评分近似3倍页数，因此不应将两项当成独立性能证据。

资源控制：构建单CPU线程，搜索最多8线程，nice15和idle I/O；GT只在GPU1空闲时使用，GPU0未使用。原有实验文件不覆盖。\n\n![曲线](heldout_curves.png)\n'''
(D/'REPORT.md').write_text(s)
