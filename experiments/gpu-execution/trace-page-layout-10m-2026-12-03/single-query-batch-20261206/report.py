from pathlib import Path
import json,statistics as st
P=Path(__file__).resolve().parent;a=json.loads((P/'analysis.json').read_text());cal=json.loads((P/'calibration.json').read_text());sel=json.loads((P/'SELECTED.json').read_text());complete=json.loads((P/'COMPLETE.json').read_text());r=[x for x in a['pairs'] if x['kind']=='selected'];name={'A':'A-demand','Ac':'A-cache','B':'B','C':'C'}
lines=['# Coupled 显式合批/融合与 split：单 query 实验','',
'本轮复用 Text2Image10M 原有索引、冻结查询与 EventLab/OnlineHbm，完成共同优化、GPU正确性检查、逐页事件检查和延迟回放。GPU阶段成本为实测；query latency和请求时刻为条件模拟，没有物理HBF或原生设备侧搜索的端到端实测。','',
'A-demand：图布局、按导航需求评分；A-cache：同图布局，整页预评分缓存但不提前准入额外导航节点；B：图布局＋页内候选准入；C：训练布局＋页内候选准入。本轮只改执行方式，保留各方法原有搜索参数与语义。','',
'## 主结果','',
'每个方法分别用1个冻结校准query，在goal=1/8/16/32中选择coupled和split各自参数，再比较两个冻结测试query的平均响应时间。goal1仍会合并所有当时已就绪页，只是不主动等待；最大批量32页。所有变体同一优化候选集。','',
'|方法|coupled goal|split goal|coupled μs|split μs|split降低|','|---|---:|---:|---:|---:|---:|']
for x in r:lines.append(f"|{name[x['method']]}|{x['coupled_goal']}|{x['split_goal']}|{x['coupled_us']:.2f}|{x['split_us']:.2f}|{x['reduction_pct']:.2f}%|")
lines+=['','测试样本仅2个独立query，每次单独执行。四方法在这2个query上的recall@10均100%；同一方法的搜索路径、页数、评分集合、FP32评分和答案未改变。它是10M索引上的机制pilot，不是原完整测试集的95.5%同召回插值，也不能把百分比与以前的26%左右布局收益叠加。','',
'与上一轮没有完整队列成本的模型相比，本轮补计R/P/D和同步/状态指令，因此新旧绝对latency口径不同。不能把绝对值变大解释为合批优化导致退化，也不能只保留较低的旧绝对值配上新的百分比。','',
'## 同合批参数对照','',
'以下为同goal配对，防止把两种调度的参数差异全部称作分离机制收益。','',
'|方法|共同goal|coupled μs|split μs|split降低|','|---|---:|---:|---:|---:|']
for x in a['pairs']:
 if x['kind']!='selected':lines.append(f"|{name[x['method']]}|{x['coupled_goal']}|{x['coupled_us']:.2f}|{x['split_us']:.2f}|{x['reduction_pct']:.2f}%|")
lines+=['','同goal8进一步分解：','', '|方法|query节省 μs|评分节省 μs|其余关键路径节省 μs|','|---|---:|---:|---:|']
for x in a['pairs']:
 if x['kind']=='same_goal_8':lines.append(f"|{name[x['method']]}|{x['saving_us']:.2f}|{x['score_saving_us']:.2f}|{x['non_score_saving_us']:.2f}|")
lines+=['','因此，本模型中的残余不全是评分调用减少：同goal8下，其余关键路径也缩短。它包含队列服务和暴露等待，不是纯HBF依赖链缩短；同goal也不保证实际批次边界完全一致。']
lines+=['','## 时间分解与下一轮请求','',
'单GPU评分服务队列下，query latency = score service + 其余关键路径时间。后者包含控制、合并、等待和无法重叠的队列服务；不能等同于纯HBF等待。producer service与GPU/HBF可重叠，不能直接相加。','',
'|方法|query节省 μs|评分节省 μs|其余时间节省 μs|评分调用 coupled→split|producer service变化 μs|','|---|---:|---:|---:|---:|---:|']
for x in r:lines.append(f"|{name[x['method']]}|{x['saving_us']:.2f}|{x['score_saving_us']:.2f}|{x['non_score_saving_us']:.2f}|{x['calls'][0]:.1f}→{x['calls'][1]:.1f}|{x['producer_service_change_us']:+.2f}|")
lines+=['','请求时刻在同一方法、同一query、同一导航epoch配对。累计提前是相对query起点的差值，各轮不能相加；epoch内提前则扣除epoch_known起点，以区分历史累计收益与本轮发请求准备变快。','',
'|方法|后续读波平均累计提前 μs|累计提前范围 μs|epoch内平均提前 μs|第一后继请求 coupled→split μs|','|---|---:|---:|---:|---:|']
for x in r:lines.append(f"|{name[x['method']]}|{x['advance_mean_us']:.2f}|{x['advance_min_us']:.2f}～{x['advance_max_us']:.2f}|{x['epoch_local_advance_mean_us']:.3f}|{x['first_successor_us'][0]:.2f}→{x['first_successor_us'][1]:.2f}|")
lines+=['','|方法|帧满阻塞 coupled→split μs|读信用满 coupled→split μs|split lease满 μs|','|---|---:|---:|---:|']
for m in sel:
 c,b=[next(x for x in a['rows'] if x['method']==m and x['split']==s and x['selected']) for s in [0,1]]
 lines.append(f"|{name[m]}|{c['frame_block_us']:.2f}→{b['frame_block_us']:.2f}|{c['credit_block_us']:.2f}→{b['credit_block_us']:.2f}|{b['lease_block_us']:.2f}|")
lines+=['','阻塞区间仅统计已有未预留fresh需求、相应资源已满的时间；不同列可以重叠，也可以与GPU评分重叠，不能相加或直接当作关键路径收益。']
lines+=['','原始逐轮数据见request_times.csv：绝对issue时间、相邻读波间隔、epoch_known后延迟均保留。没有用round乘固定延迟。图搜索轮次没有因执行优化改变，split只改变已知请求与评分的调度。','',
'## 新增队列成本','',
'共同实现采用设备范围acquire/release；所有权唯一时移除多余全局fence和RMW，信用按生产批量聚合。R=申请描述符/信用；P=发布状态和FIFO索引、split归还信用；D=取出FIFO索引并准备评分批次。三者由同一个生产者代理串行执行。GPU评分融合acquire、精确评分、完成状态与coupled信用归还；同时测量未融合版本，按形状选择较快者，四方法同样享有。融合不包含完整frontier/top-L更新。','',
'|模式|批页数|R μs|P μs|D μs|','|---|---:|---:|---:|---:|']
for x in cal['producer']:
 if x['pages'] in [1,32]:lines.append(f"|{'split' if x['split'] else 'coupled'}|{x['pages']}|{x['reserve_ns']/1000:.3f}|{x['publish_ns']/1000:.3f}|{x['dispatch_ns']/1000:.3f}|")
lines+=['','这些是单批指令服务成本，不是每页固定值；回放按实际批量和串行生产者占用收费，包含新增FIFO。消费者成本包括warm CUDA Graph中的kernel执行/启动间隔；生产者采用持久化代理假设，不为每次R/P/D另加kernel启动。先用clock64测每次操作周期，再用整个probe的globaltimer/周期差校准；直接globaltimer采样因约1024ns量化曾产生零中位数，该结果已作废并保留，未用于最终回放。','',
'生产者测量每轮执行完整合法生命周期。消费者计时循环禁用错误检查但仍执行状态操作；这些计时循环不代表持续合法的整条查询流水线，完整生命周期正确性另测。当前数据是阶段模型，不足以证明原生persistent实现的端到端性能。','',
'## 正确性和资源','',
f"- 小图48个配置，15种关键事件删除反例；GPU48种生命周期/评分组合，槽位和FIFO各10000代并发复用；8个真实query评分逐bit一致。最终{complete['cal_cases']}个校准回放、{complete['test_cases']}个测试回放均通过逐页检查。",
'- 每个fresh页必须reserve→issue→read_done→HBM可见→publish→FIFO dispatch→score→lease归还；split在publish后归还I/O帧，coupled在score批完成后归还。未评分节点不得导航，当前epoch提交前不得启动下一epoch。',
'- 原路径/页数/评分数不变；每次query冷缓存，缓存读一次保留、每query256MiB；32个I/O帧与读信用、128个就绪lease、最多32页评分批。固定8GiB设备容量、相同状态/描述符/控制scratch预算，生产者1个32线程CTA和评分资源预算均相同。',
'- cached组的索引准备也收取D成本。cached任务使用既有控制scratch，不占fresh lease；ready环128索引和batch32索引在原共同预留空间内。',
'- 验证只支持当前单query流水线；没有外推多query并发性能或使用新beam、量化、Tensor Core、未来信息。','',
'## 证据边界','',
'- HBF sense=2.72μs、core16B/ns沿用现有模拟配置；非物理HBF测量。warm GPU矩阵与状态指令测量不能替代实际DMA、页解析、轮询/doorbell、L1/L2冷状态和生产者/消费者共享缓存争用的校准。',
'- 描述符指令使用温热固定槽位fixture；FIFO并发正确性覆盖环绕复用，但完整128lease地址分布下的并发性能未实测。图控制和合并沿用原阶段成本。',
'- 当前按评分批完成归还coupled信用；每CTA完成即归还、完整持久化frontier融合、自适应超时/按到达预测合批仍可能强化coupled。因此残余只针对本次明确实现与调度族，不能称为不可消除的独立收益或最好结果。',
'- 两个独立测试query不足以做总体尾延迟或统计显著性结论。每形状重复计时不是更多独立query。','',
'## 保留证据和服务器使用','',
'所有中间版本和无效计时保留：initial_legacy_atomic、invalid_timer_quantization、conservative_order、minimal_without_fifo等；最终根目录成本来自fifo_order，执行manifest记录哈希。版本替换前仅暂停自己的driver，等待自己的子进程结束，没有修改运行中成本文件。',
'GPU校准仅使用无其他compute任务的GPU0，分组前后检查；GPU1的外来任务未操作。回放最多4个nice19 CPU worker，独立/dev/shm目录，不改GPU时钟、功率、驱动或其他进程。',
'主要工件：CONTRACT.md、queue.cu/cubin、gpu_fifo.py、calibration.json、dispatch.json、replay.cpp、checks.py、run_matrix.py、MANIFEST.json、events/*/{command.json,ledger.jsonl,PASS.json,VALIDATED.json}、analysis.json、request_times.csv、FINAL_CHECKS.json。']
lines[3:3]=[f"本次条件模型中，优化后的split相对优化后的coupled，四方法平均query latency降幅为{min(x['reduction_pct'] for x in r):.2f}%～{max(x['reduction_pct'] for x in r):.2f}%。这确认本次实现/调度族中存在残余；不证明真实HBF端到端加速或相对所有兼容强基线不可消除的独立收益。",'']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
