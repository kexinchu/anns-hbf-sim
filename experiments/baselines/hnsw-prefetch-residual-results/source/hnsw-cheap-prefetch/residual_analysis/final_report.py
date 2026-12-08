import socket,json
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys') or socket.gethostname().split('.')[0]=='kexin-server'
R=Path(__file__).resolve().parent
a=json.loads((R/'confirmation527_results.json').read_text());assert a['complete']
s=a['paired_statistics'];meta=a['trace_metadata']
lines=['# HNSW 预取剩余空间：条件归因与独立确认','',
'结论：主要剩余是提前覆盖跨多个 parent 的未来有用页。当前 parent 排序错误、只选少量 parent、ready 波切换到 queue8，以及页用途/顺序有强交互。Bank 串行不是主要解释；本缓存规模下增加 bank 槽位没有独立收益。不能将单因素差额相加成百分比分账。','',
'全部训练、GPU计时、回放、统计和绘图只在 cloudsys01 执行。本地仅查看/复制工件。GPU成本来自 A6000（物理GDDR6），HBF及逻辑HBM预算是模型。这里没有实测HBF整机端到端结果。','',
'## 1. 原21%数字的含义','',
'21%是原有cost-aware策略把评分/prep设零后的结果，仍保留ready门控；它不是免费预测的最优上界。ready门控会把top2改为queue8，而非单纯停止预测。关闭门控却不保留queue8会退化；保留队列覆盖再补新frontier才是兼容组合。','',
'诊断固定旧fresh前256个查询、16MiB PQ8t占用、1976原始页缓存、pin0、window128，保持相同graph/page/bank和共同精确距离计算。Gorder免费原策略149.802us、同条件页oracle111.832us，差37.970us。','',
'|条件干预|Gorder收益us|解释|','|---|---:|---|',
'|只纠正下一parent，仍top2|9.374|parent排序错误是真实残余，但不是全部|',
'|固定原top2，只删未来无用页|1.411|小候选集合内错误页过滤作用有限|',
'|同PQ排序，top2扩大到top8，评分免费|8.531|宽度有潜力，错误预取约191→1012页/query|',
'|取消bank串行并放宽槽位，对预测器-oracle差距的缩小|5.361|约14.1%；不是单看预测器的硬件加速|',
'|只放宽bank槽位|0|此host-cache regime下不是主要限制|',
'|同wave窗口释放后合法补发|0.293|有小但非零机会，不能解释主要差距|','',
'Porder方向一致：parent修正9.195us、固定top2过滤1.259us、top2→8为8.339us；bank/slot联合仅解释15.3%的条件差距，合法补发0.306us。','',
'最大空间出现在宽候选与未来页用途筛选的组合：Gorder宽union、保ready gate时，未来用途过滤可将161.742us降至132.697us，再只改变有用页间顺序降至129.843us。这29.045us是相对该宽union基线的条件收益，绝不能再加到原top2基线的其他收益上。进一步在ready波也使用有用的宽union，原序116.936us、未来首次用途排序111.832us。这些选择使用未来知识，不是可直接部署的策略。','',
'约83%的首次需求页提前至少两波已合法暴露。非法提前读取下一波才暴露的地址还可省约13us，但违反可见性，未算入可实现收益。候选集合已暴露并不等于没有调度机会；另测同wave合法retry后，其实际空间仍只有约0.3us。','',
'## 2. 计入真实成本后的候选','',
'独立验证集调优普通预取400个配置；候选比较两阶段先发宽度、PQ阈值、原始页热缓存比例、请求窗口及top4/top8。普通预取选queue8/window128/pin75%。GPU实测no-gate top2=1.668us、带门限最保守1.977us、top4/top8=2.679/3.629us；query prep=5.482us。','',
'最优候选：queue4邻接页先发，随后无门限补充PQ8t frontier top2和queue8剩余候选；ready时仍直接queue8，pin0，window128。第一阶段已发数量从本波128额度中扣除，两个阶段共享在途窗口，不免费取消。它不是高置信过滤，仍然只用当前query及当前已暴露图地址。显式no-gate路径复用已验证的frontier top2输出，未用未来parent或页用途。','',
'GPU代价计入后，扩大到top4/top8的最佳验证值约165–166us，比普通预取更慢；关闭ready门控在32-query实付对照退化约49%。这些失败配置保留在证据中。','',
'## 3. 冻结后527个全新query确认','',
f'配置冻结后才生成并运行527条剩余内容独立查询；全部答案集与原生FAISS一致，recall@10={meta["recall10"]:.6f}。不在确认集重新选参。普通预取、候选和既有validation冻结的全pool页oracle使用同16MiB总增量预算，公共graph/upper vectors/maps/search state相同。','',
'|布局|普通us|候选us|节省us与配对95%CI|改善|两跳oracle参考us|兑现剩余收益|',
'|---|---:|---:|---|---:|---:|---:|']
for layout,z in s.items():
 ci=z['saved_ci95_us'];cap=z['capture_ci95']
 lines.append(f'|{layout}|{z["ordinary_us"]:.3f}|{z["candidate_us"]:.3f}|{z["saved_us"]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]|{z["saved_pct"]:.2f}%|{z["oracle_us"]:.3f}|{100*z["oracle_capture"]:.2f}% [{100*cap[0]:.2f}%, {100*cap[1]:.2f}%]|')
lines+=['','兑现比例=(普通−候选)/(普通−oracle)。oracle知道未来用途，但只选当前暴露的queue/frontier邻居页，仍付sense、整页传输、bank/channel/buffer限制与共同精确计算；它是可行先知参考，不是全局最优证明。','',
'## 4. 代价与证据边界','','|Gorder 每query|普通|候选|','|---|---:|---:|']
b=a['results']['gorder']['ordinary'];c=a['results']['gorder']['candidate']
for k,label in [('senses','sense次数'),('wrong_prefetch','错误预取页'),('wrong_prefetch_bytes','错误预取bytes'),('demand_spec_bank_block_us','spec对demand的bank阻塞us'),('p95_us','p95 us'),('p99_us','p99 us')]:
 lines.append(f'|{label}|{b["summary"].get(k,0):.3f}|{c["summary"].get(k,0):.3f}|')
lines+=['',
'同总内存并非同缓存页数：普通有3958原始页（2968 pinned+990 LRU），候选的8,000,000B codes、139,276B assets、9,216B scratch计入后剩1976 LRU页。动态LRU每query冷启动，训练选择的pins与codes持久warm，启动加载单列。新增请求、错误sense与整页传输均已计费。','',
'这是单query低负载下用更多存储工作换约4%等待改善，不是sense/带宽优化，也没有证明多query并发吞吐改善。共同graph/queue controller仍理想化，尚未实测完整集成kernel；GPU primitive实测不等于HBF整机测量。额外未计入的、无法重叠的控制成本若超过约6.2–6.5us/query，即可吃掉本轮收益。','',
'因此，发现了能在独立查询上兑现一小部分oracle空间的因果机制；最大的剩余依然需要更准确地提前选择跨parent的有用页，不能靠盲目加宽、扩buffer或简单换预取时机解决。','',
'详细工件：FACTOR_ATTRIBUTION.md、HARDWARE_ATTRIBUTION.md、LEGAL_RETRY_ATTRIBUTION.md、PAGE_RELEASE_ATTRIBUTION.md、confirmation527_results.json、candidate_final_frozen.json、GPU原始计时及源码。']
(R/'FINAL_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for ax,layout in zip(axs,['gorder','porder']):
 z=s[layout];v=[z['ordinary_us'],z['candidate_us'],z['oracle_us']]
 bars=ax.bar(['Tuned ordinary','Causal candidate','Two-hop reference'],v,color=['#727c8e','#247ba0','#60a561'])
 for bar,value in zip(bars,v):ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.2f}',ha='center',fontsize=9)
 ax.set_ylim(0,180);ax.set_title(layout);ax.tick_params(axis='x',labelsize=8);ax.set_ylabel('Modeled latency with measured GPU costs (us)')
fig.suptitle('Frozen confirmation: 527 unseen queries, same 16 MiB incremental budget')
fig.tight_layout();fig.savefig(R/'confirmation527_latency.png',dpi=180);fig.savefig(R/'confirmation527_latency.pdf')
print('FINAL_ANALYSIS.md and confirmation figure generated remotely')
