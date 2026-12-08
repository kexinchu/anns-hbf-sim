import json,csv,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
s=json.loads((P/'primary_summary.json').read_text());audit=json.loads((P/'primary_audit.json').read_text());pairs=json.loads((P/'paired_differences.json').read_text())
def row(lat,k,o=0):return next(r for r in s if (r['latency_ns'],r['extra'],r['overlap'])==(lat,k,o))
lines=['# 图结构后继 1–4 页：完整搜索实测','',
'本次所有主表时间均来自 A6000 上从入口、实际读页/预取、精确评分、候选更新，到停止并传回结果的完整搜索运行。预取改变真实搜索轨迹；没有用固定轨迹重放或微基准乘次数产生主表。','',
'规则：需求页 A 来自真实图展开；A+1…A+k 是 A 页内节点出边聚合后，按连接数降序、页 ID 升序排列的前 k 个未读取目标页，不是物理连续页。关联目录在查询前构建并驻留 GPU，故预取地址提前合法可用。所有读入页内完整向量都参与精确 FP32 评分。','',
'10M Text2Image，200D FP32 内积，degree64，BFS 页布局，4KiB 页含 3 条完整向量/邻接记录。B=1，固定 v4 beam128/width64。40 个查询（80:88、112:144），包含困难查询86/87。每配置3次完整无插桩计时，先对每查询取中位数，再对40条取平均；距离核时间来自单独完整 profile。','',
'## 完整执行结果','',
'“20us注入”指在完整运行内通过GPU定时等待落实读取延迟后的实测壁钟，不是物理 HBF 设备成绩。两种模式执行相同导航和预取逻辑。','',
'|额外预取 k|recall@10|原生完整ms|20us注入完整ms|读页数|I/O组数|图展开批次|20us模式距离核ms|',
'|---:|---:|---:|---:|---:|---:|---:|---:|']
for k in range(5):
 a,b=row(0,k),row(20000,k)
 lines.append(f"|{k}|{b['recall']*100:.2f}%|{a['wall_us']/1000:.3f}|{b['wall_us']/1000:.3f}|{b['pages']:.2f}|{b['rounds']:.2f}|{b['search_rounds']:.2f}|{b['distance_us']/1000:.3f}|")
base=row(20000,0);valid=[r for r in s if r['latency_ns']==20000 and not r['overlap'] and r['meets_recall95']];best=min(valid,key=lambda r:r['wall_us']) if valid else None
lines+=['','k=1表示总计最多2页，k=4最多5页。I/O组数是一组实际返回并评分的次数；图展开批次是从frontier选择一批待展开节点的次数，排除入口初始化，可能有无需新增I/O的批次。两者不能混称搜索轮次。', '']
if best:
 lines += [f"在实测离散点中，20us注入模式最低平均延迟为 k={best['extra']}：{best['wall_us']/1000:.3f}ms，相对k=0下降{(1-best['wall_us']/base['wall_us'])*100:.2f}%，加速{base['wall_us']/best['wall_us']:.3f}倍；读页量为{best['pages']/base['pages']:.3f}倍。",'']
comparison=next(r for r in pairs if r.get('comparison')=='k3 minus k4' and r['latency_ns']==20000)
lo,hi=comparison['paired_bootstrap95_us']
lines += [f"k=3减k=4的配对平均差为{comparison['mean_saved_us']/1000:.3f}ms，查询配对bootstrap区间[{lo/1000:.3f}, {hi/1000:.3f}]ms，跨过0；这组样本未分出稳定快慢。按>=95%门槛，k=3比k=4少读{(1-row(20000,3)['pages']/row(20000,4)['pages'])*100:.2f}%，而k=4 recall更高。",'',f"无延迟注入时，k=4原生完整延迟为{row(0,4)['wall_us']/1000:.3f}ms，k=0为{row(0,0)['wall_us']/1000:.3f}ms。",'']
for lat in (0,20000):
 a,b=row(lat,4),row(lat,4,1)
 lines.append(f"k=4，latency={lat/1000:g}us：整组 {a['wall_us']/1000:.3f}ms，拆分双流 {b['wall_us']/1000:.3f}ms；拆分相对变化 {(b['wall_us']/a['wall_us']-1)*100:+.2f}%。两者答案、页集合及展开数量一致。")
lines+=['','流水仅在k=4做主比较：需求1页先计算，预取后缀在另一个stream搬运。两块共享读取发出时刻，下一组必须等待当前组计算结束；不做跨搜索批次的未来地址猜测。没有穷举k=1..3的流水实现。','',
'## 质量门槛、比较边界','',
'固定相同搜索参数来隔离预取规则；逐配置报告是否达到平均recall>=95%，没有将结果调到恰好95%，因此不是全参数空间的95%最优算法。40条为历史查询复用，是探索性样本，不能当作未见数据上的最终确认。单个查询可能显著低于95%；所有逐查询结果均保留。', '',
'新增读取不等于新增有效搜索进展。结合上表的页数、I/O组数及图展开批次，判断收益来自把更多页放进一次读取/评分，还是减少了图展开本身。距离核累计耗时包含候选key生成，来自独立插桩profile；不是纯浮点算术时间，也不能直接从wall中相减当精确控制开销。', '',
'原生wall包含逐组GPU/主机状态同步、launch和候选管理；这些当前实现成本不能冒充图搜索不可消除的理论下界。本实验只比较用户指定小页组策略，不能据此宣称优于原v4的所有需求页大批并行读取。', '',
'## 延迟注入实现','',
'GPU globaltimer 是纳秒计时器，见 [NVIDIA CUTLASS官方说明](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_arch.html)。每组统一issue timestamp；每个页在deadline之前不能复制：20us读延迟，pageID%512同bank串行，以及理想3TB/s传输偏移。两个stream的块共享同一timestamp，避免错误地累加两次独立20us。逐页记录实际ready delta并逐条核验。','',
'这是实际执行的延迟注入仿真。A6000真实内存是GDDR6，数据源仍在GPU resident backing，复制与等待kernel也占GPU资源；真实HBF控制器、随机读粒度、bank映射和传输通路没有校准。报告不声称测到了真实HBF/HBM性能或吃满3TB/s。GPU内目录/count约0.64GB，另有映射、访问状态及512MiB缓存；已释放不使用的页中心。', '',
'## 正确性与可复现性','',
f"主审计：{audit['query_count']}个查询，{audit['latency_mode_pairs']}组延迟模式配对结果一致，{audit['split_pairs']}组整组/流水结果一致；k=0在{audit['baseline_matches_v4_queries']}个查询的top10及完整访问页集合与原v4一致。",'',
'另对真实完整trace用CPU逐步重建候选排序、节点批次展开、需求页、前k个合法预取页、终止条件和top10；不是只校验最终recall。重复计时答案、页去重、每组上限和每页注入deadline也逐一检查。原始计时、trace、源码、失败探索和guard日志都归档。','',
'初始width1导航试验与部分大beam探测保留在pilot目录，因改变了v4导航且未过质量门槛，不作为主比较。最终primary系列恢复width64，源码分别保存。详见 PRIMARY_PROTOCOL.md 和 REPRODUCE.md。','',
'主工件：primary_summary.json、primary_per_query.json、paired_differences.json、primary_audit.json、各primary目录audit.json与navigation_audit.json；完整日志/trace见raw_evidence.tgz。']
(P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
with (P/'results.csv').open('w') as f:
 fields=list(s[0]);w=csv.DictWriter(f,fields);w.writeheader();w.writerows(s)
print('\n'.join(lines[:22]));print('PAIRED CI',json.dumps(pairs))
