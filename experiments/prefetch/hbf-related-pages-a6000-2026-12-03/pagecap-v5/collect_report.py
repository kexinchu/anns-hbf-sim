import json,statistics,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def get(name):return json.loads((P/name).read_text())
tune=get('tune/summary.json');extension=get('extended-tune/summary.json');test=get('test/summary.json')
# This section is a failed recall gate, not matched-recall speedup.
points=[r for r in test if r['budget']==8192 and r['queries']==32]
points.sort(key=lambda r:(r['extra'],r['rule'],r['overlap']))
lines=['# A6000 严格小页组实验：保留未达标结果','',
'本次使用后续 retry-v4 的页面打包、精确 FP32 评分、Faiss 有界 top-k、双流及有限资源模型代码。为实现每轮最多 1+16 页，新增页级 frontier 驱动；它改变了导航语义，不能视作原生 CAGRA 或 v4 的等价优化。','',
'GPU：A6000 GPU1；10M Text2Image，200D FP32 内积，degree64，既有 BFS 布局；4KiB 页存 3 个完整向量及邻接表。B=1。16 个调参查询，32 个另组验证查询，均为历史查询池复用，不是未见数据上的确认实验。','',
'## 结论与 recall 门槛','',
f"8,192 页全扫描最高调参 recall={max(r['recall'] for r in tune):.5f}；32,768 页扩展扫描最高={max(r['recall'] for r in extension):.5f}。",
'若未达到 0.95，本次没有合格的 95% recall 最优预取页数。下表是固定 8,192 页的诊断比较，不是同 95% recall 加速。验证配置在读取验证查询结果之前冻结。','',
'|额外页|规则|分块重叠|recall@10|resident实测ms|条件HBF总ms|读取页|依赖wave|精确距离kernel ms|控制等残差ms|',
'|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
names={0:'已有候选扩大宽度',1:'图边数',2:'图目录+查询中心',3:'固定hash对照'}
for r in points:
 lines.append(f"|{r['extra']}|{names[r['rule']]}|{r['overlap']}|{r['recall']:.5f}|{r['wall_us']/1000:.3f}|{r['model_20_us']/1000:.3f}|{r['budget']}|{r['rounds']:.2f}|{r['distance_us']/1000:.3f}|{r['residual_us']/1000:.3f}|")
lines += ['','每个页只读一次；每页约 3 次精确向量评分。distance 列仅计载荷评分 kernel，不含 top-k，也不含页中心的导航评分；这些成本均保留在整体时间。round 指一次页组返回、评分、生成后续候选的依赖 wave，不等于 v4 的节点展开轮次。','',
'## 关联页与执行规则','',
'离线将同页三个节点的 192 条出边映射到目标页，以边数保留 top32（相同计数按 ID）。在线选择：图边数；同一 top32 中的 query-centroid 内积；固定 hash 负对照。普通扩大宽度对照直接取已有页 frontier 的前几个页。关联预取地址来自驻留目录，不需要提前读取未知节点的向量；精确评分只读已搬入 cache 的数据。','',
'所有方案共用 512 项页 frontier，需求页按页中心与查询的相似度选取。所有已到达页的节点均评分并暴露其真实邻接表；被有界队列丢弃且已发现的页不重新插入。这是本次导航设计，页中心不是页内最好节点的距离界，因此可能丢失真正有价值的路径。召回停滞不能推断所有关联页方法都失败。','',
'全组模式先搬运整组再评分；重叠模式分为需求页 1 个和额外页后缀，用两个 stream/两个块 buffer。两块地址均在当轮开始时已知；下一轮地址在本轮计算之后生成，无未来地址 oracle。','',
'## HBF 模型和硬件边界','',
'默认假设读取延迟 20us、链路 3TB/s、QD256、512 banks，bank=pageID%512；输出另含 3us/50us 灵敏度。模型保留有限 bank、队列、链路、buffer 与因果依赖。它参考既有模拟器的约束，复用 v4 的独立事件模型；不是 EventLab 全栈执行，也未通过物理 HBF 校准。','',
'预测总时间 = 无插桩 resident wall − 独立 profile 重建的 resident gather/compute 最早时间 + HBF/compute 事件流水时间。主机、队列、导航、launch 等残差保持不变；不截断负残差。一次 profile 的扰动及残差替换是模型限制。此前 checkpoint 的结果复制计入累计时间，当前最终结果复制在计时外。','',
'A6000 使用 GDDR6。GPU resident backing 仅作为外部存储的功能后端；这里没有实际 HBF→HBM 传输。页中心约 2.67GB，top32 页目录及计数约 0.64GB，另加映射与 512MiB cache；这些不是免费元数据。布局和索引构建时间不计入单查询。','',
'在仅 17 个 4KiB 页并发、20us 延迟下，即使没有计算/控制开销，单查询理想带宽上限也约 3.48GB/s（3TB/s 的 0.116%）。小页组主要摊销等待与调用成本，不能据此声称用满 HBF 带宽。','',
'## 后续 v4 强参考','',
'下面复算已有 retry-v4 工件中相同 32 个验证查询的均值，不是本次新测量，也不是同算法/同并发上限的配对速度比。v4 每轮允许成百上千个需求页，因此与严格 17 页上限有本质差别。','',
'|v4配置(tile,related,version)|recall|resident ms|条件HBF ms|页数|搜索轮次|','|---|---:|---:|---:|---:|---:|']
for r in get('archived_v4_reference.json'):
 lines.append(f"|{r['config']}|{r['recall']:.5f}|{r['gpu_ms']:.3f}|{r['default_ms']:.3f}|{r['pages']:.2f}|{r['rounds']:.2f}|")
lines+=['','该参考已超过 95% recall，且绝对延迟远低于本次页级导航。因此即便小页方案相对单页有明显时间下降，也不能宣称相对强基线有收益。更有价值的后续问题是保留 v4 的导航质量，只限制/改变合法 I/O 发出方式；不能把本次弱导航的巨大单页成本当作优化空间。','',
'## 正确性和证据','',
'48 个查询：对 10M 全量向量执行禁用 TF32 的 FP32 GEMM 检索，top20 用 FP64 重排，与历史 top10 集合一致。抽查五类真实 trace：CPU 重建页目录、核验地址来源、逐页精确评分和 top10，与 GPU 一致；重复页/非法首读页负向测试被拒绝。每配置三次无插桩计时和一次独立 profile；重复答案及页数一致性、整组/分块答案一致性、模型 Python/C++ 差分见 JSON 审计。','',
'所有验证均为功能与条件模型检查，不是 HBF 性能校准。GPU1 guard 监测同卡外来进程；GPU0 保持原有作业。','',
'核心文件：PROTOCOL.md、pagecap.cu、pagecap-validation.cu、frozen_selection.json、tune/summary.json、extended-tune/summary.json、test/summary.json、payload_audit.json、ground_truth_audit.json、final_audit.json。raw_evidence.tgz 保存完整 trace、重复计时、guard、编译日志、源码和前期诊断；MANIFEST.json 保存本地工件校验值。']
(P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:22]))

fixed=get('fixed_replay_summary.json')
control=['## 保持高召回的固定轨迹对照','',
'以下是同一批 32 个查询的 v4 轨迹重放：recall@10=99.6875%，读取页集合不变，只改变已知需求页的分组。使用本次 A6000 新测的 1–17 页 warm-cache 精确评分/top128 合并成本。它是条件预测，不是新完整搜索实测；额外逐块 dispatch 开销未测，假设可以 capture/amortize，因此是理想 payload 执行估计。','',
'每组最多 g 个在途读请求；非重叠只有一个组 buffer，流水有两个组 buffer，最多驻留 2g 页，但在途读请求仍不超过 g。下一搜索轮必须等待当前轮所有组计算完成。','',
'|每组页数|recall|每查询读页|搜索轮次|I/O组数|距离kernel合计ms|串行模型ms|读算流水模型ms|',
'|---:|---:|---:|---:|---:|---:|---:|---:|']
for g in (1,3,5,9,17):
 a=next(r for r in fixed if r['related']==0 and r['group']==g and r['buffers']==1 and r['lat_us']==20)
 b=next(r for r in fixed if r['related']==0 and r['group']==g and r['buffers']==2 and r['lat_us']==20)
 control.append(f"|{g}|{a['recall']:.5f}|{a['pages']:.2f}|{a['search_rounds']:.2f}|{a['io_groups']:.2f}|{a['distance_us']/1000:.3f}|{a['modeled_us']/1000:.3f}|{b['modeled_us']/1000:.3f}|")
a=next(r for r in fixed if r['related']==0 and r['group']==17 and r['buffers']==2 and r['lat_us']==20)
b=next(r for r in fixed if r['related']==1 and r['group']==17 and r['buffers']==2 and r['lat_us']==20)
control+=['',f"同样 g=17、双 buffer 时，原 v4 关联规则轨迹模型为 {b['modeled_us']/1000:.3f}ms，普通宽展开轨迹为 {a['modeled_us']/1000:.3f}ms。关联规则本身的控制开销保留；两者不是本次重新导航产生的轨迹。",'',
'这里的收益来自减少串行读取组并摊销 GPU kernel/top-k 成本，搜索轮数没有变少。不能将它解释为关联页成功跳过了后续图搜索轮次。99.6875% 达到 >=95% 门槛，但没有进一步将原生搜索调到恰好 95%；因此不是全算法空间的 95% 最优值。','',
'小页组选择范围内的最优，不等于相对原 v4 宽展开的提升：原 v4 可发出远多于 17 个读请求，后续强参考约 2ms。', '']
text=(P/'RESULTS.md').read_text()
pos=text.index('## 结论与 recall 门槛')
text=text[:pos]+'\n'.join(control)+'\n'+text[pos:]
(P/'RESULTS.md').write_text(text)
