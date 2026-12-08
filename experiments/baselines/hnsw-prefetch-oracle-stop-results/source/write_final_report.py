import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,shutil
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;O=D/'report'
a=json.loads((O/'aggregate.json').read_text())
def row(layout,label,rate=24000,closed=False):
 return next(x for x in a if x['layout']==layout and x['label']==label and x['rate']==rate and x['closed']==closed)
def gain(v,b):return 100*(1-v/b)
names=[('ordinary','普通预取'),('actual_pq','原实测成本 PQ'),('old_zero_execution','旧免费执行、仍排队'),('code_all','即时免费、旧参数'),('instant_retuned_code','即时免费、重新调优、保留 code'),('reclaim_filter','旧参数：回收 code + owner-future 过滤'),('proposal_oracle_code','重调后：固定候选集 next-use oracle，保留 code'),('proposal_oracle_reclaim','固定候选集 next-use oracle，回收 code'),('h2_code_selected_start','真实未来两波 oracle，保留 code'),('future_h2','真实未来两波 oracle，回收 code')]
lines=['# PQ 预取的缓存、错误目标与时机：条件 oracle 停止检验','','## 决定','','不满足停止整个预测预取方向的条件。真实未来页面的同物理预算条件 oracle 仍显示约 18–23% 吞吐收益。另一方面，仅压低当前评分成本不是高并发净收益的主要来源：即使重新调优真正免费的 PQ，闭环吞吐仍基本追平普通预取。低负载有约 7% 平均延迟的免费条件空间，不能笼统声称评分优化在所有负载下都无意义。实际可部署方案的净收益尚未被本轮证明。','','## 首先更正旧免费定义','','前轮 free-score 仅将 prep/score GPU 执行忙时置零，但 score task 仍进入 GPU 队列，exact 又等待 decision_done。Gorder 16k 两个 seed 的平均 score queue wait 仍为 155.63/152.76 us/query。新 InstantPrediction 直接在 wave entry 给出原 PQ 决策，断言 GPU prep/score task 数均为零。旧实验应称“零执行成本、保留队列/barrier”，不能当即时信息上界。','','移除队列不保证单调加速：它改变发出时机、缓存污染、ready-gate 和 GPU 合批。远程最小反例表明 zero-I/O 可把原 B2 拆为两个 B1，使一个请求从 11.586 us 变成 18.800 us。不能把 score_queue_wait 直接从 response 中减去，也不能把一次 greedy zero-I/O replay 当严格最优界。','','## 同预算结果','','以下均为两个配对到达种子的均值。p99 为所有 measured arrivals 的 response，包含入口排队；闭环为固定32-active、始终有请求可入场的完成吞吐。每个开环运行527 warmup +2108 measured arrivals；所有请求排空。','','|方案|Gorder p99@16k ms|Porder p99@16k ms|Gorder 闭环 kQPS|Porder 闭环 kQPS|','|---|---:|---:|---:|---:|']
for label,name in names:
 rs=[row(l,label,16000) for l in ['gorder','porder']];cs=[row(l,label,24000,True) for l in ['gorder','porder']]
 lines.append(f"|{name}|{rs[0]['p99_response_us']/1000:.3f}|{rs[1]['p99_response_us']/1000:.3f}|{cs[0]['completed_qps']/1000:.3f}|{cs[1]['completed_qps']/1000:.3f}|")
lines+=['','免费 PQ 重新搜索 prequeue、top-k、postqueue、window、ready-gate 和 gate，补测 top4/top8 与 pin 单轴，再用完整验证集两seed选择，最终冻结测试。top4/top8的免费条件不冒充已测原生kernel；它们不增加既有code容量和ranking scratch预算。','','### 评分优化的空间依赖负载','','|布局|负载|重调免费 PQ 的 mean 改善|p99 改善|状态|','|---|---:|---:|---:|---|']
for layout in ['gorder','porder']:
 for rate in [1000,16000,24000]:
  x=row(layout,'instant_retuned_code',rate);b=row(layout,'ordinary',rate)
  lines.append(f"|{layout}|{rate}|{gain(x['mean_response_us'],b['mean_response_us']):.2f}%|{gain(x['p99_response_us'],b['p99_response_us']):.2f}%|{','.join(x['stability'])}|")
lines+=['','1k 下仍有乐观的延迟空间；16k 下免费评分的p99收益约3–4%，平均收益更小；24k接近普通方法的饱和边界，不应把有限流的尾部变化称为稳态显著收益。保留code的重调免费PQ闭环没有达到预设5%容量门槛。上述免费延迟已经去掉预测执行和排队成本，实际实现必须在此基础上计入全部代价。','','### 缓存与错误预取','','固定原参数的2×2表用于分解条件效应，不能直接相加：回收code会改变cache命中、ready-gate和目标；owner-future过滤会删除跨query可能有用的页面，也不能保证具体预取分配最终被使用。']
for layout in ['gorder','porder']:
 x=row(layout,'reclaim_filter',24000,True);b=row(layout,'ordinary',24000,True)
 lines.append(f"\n{layout}：即时免费 + 回收code + owner-future过滤的闭环相对普通仅提高 {100*(x['completed_qps']/b['completed_qps']-1):.2f}%。")
lines+=['','过滤后仍有 globally-unused physical reads：目标页未来虽有需求，但这次分配可能使用前被驱逐、之后重读。它排除的是 owner-futureless target，不是所有时机错误。24k部分条件及普通基线存在 ambiguous seed，临界负载的p99大百分比变化不可等同为容量收益。','','### 固定候选集合，仅让 oracle 选择下次会用到的页','','使用新免费PQ选中的参数，oracle每wave只取当时PQ preissue∪prepare集合，按真实首次未来使用排序、删除never与超出horizon的页；所有发出页都断言属于原集合。horizon只在validation从1/2/8/128中选择。它不补漏预测目标，却拥有现实不可见的next-use信息，仍不是可部署算法或最优调度证明。']
for layout in ['gorder','porder']:
 b=row(layout,'ordinary',24000,True);c=row(layout,'proposal_oracle_code',24000,True);r=row(layout,'proposal_oracle_reclaim',24000,True)
 lines.append(f"\n{layout}：保留code时容量改善 {100*(c['completed_qps']/b['completed_qps']-1):.2f}%；回收code后 {100*(r['completed_qps']/b['completed_qps']-1):.2f}%。")
lines+=['','这说明错误目标与过早发出仍有一些空间，但在保留当前code的条件下，仅在现有目标集合中完美筛选/排序，容量收益约3–4%，明显低于真实未来目标oracle。低负载和16k的尾延迟仍可能改善，不应将容量结论扩大到所有指标。','','### 剩余最大差距：正确目标覆盖','','新的免费重调参数在64-query诊断中，下一波cold页逻辑覆盖为74.12%/73.40%，未来两波为41.73%/41.18%，两波cold整frontier覆盖仅7.13%/7.04%。因此约58%的两波cold目标不在当时逻辑proposal集合中，单纯删除错误目标或排序无法补上。cold proposal中owner-never约27.31%/20.95%。这些是窗口准入前的逻辑覆盖，不是物理到达命中；小诊断保留cache反馈，不能当全量质量估计。','','真实未来1波oracle闭环约29.6–29.7k；两波约30.3–30.4k。多数空间已经出现在下一波正确目标。两波oracle保留code也有约18–19%容量收益，说明释放code空间不能解释主要收益。它用未来真实demand页同时修复误预测、漏预测与提前量，不能把相对filtered-PQ的全部差额归为时机。','','固定h2/window交叉code retained/reclaimed与admission/L0启动。两种启动策略的闭环差通常不足1%，更早启动没有解释约20%的容量差。admission还知道上层导航终点，并在upper阶段重试初始窗口；它不是纯粹把一次发出时间平移。L0-only对照仍有明显收益，详细数值在TABLES.md。','','## 什么是上界，什么只是oracle结果','','这些同物理预算oracle实际运行了明确的先知策略，是“存在该条件收益”的证据；没有求解全局最优，不能称可证最大收益。数学松界单独保存：平均每query 75.579个精确阶段，最小GPU时间/任务0.394323us，得到渐近吞吐上界33.554k QPS；查询链平均延迟下界748.239us。no-HBF辅助重放达到约33.539k，与容量松界接近，但它放宽了物理数据供应，不能当部署结果。','','严格界仍比普通24.8k宽约35%，且已有同预算合法物理调度的先知结果超过5%门槛，因此“上界也不显著则停止”条件未触发。当前实际PQ方案的净收益仍为负；若以高并发吞吐为目标，不再把单独评分kernel加速当主要方向。真正值得检验的是如何以实际可承担的成本提高近期目标覆盖并避免错误/过早发出，而不能把先知结果计作已经兑现。','','## 资源、验证与限制','','全部原生成本来源、模拟、选参、统计、绘图均在cloudsys01完成，本地仅保存工件。主模型使用实测A6000 GPU primitives加共享HBF事件模型，不是HBF实机端到端测试。256 banks、16 channels、每bank2 slots、sense2.72us、4KiB页、每channel24GB/s/32credits；共享spec window512，最多32 active。16MiB增量池加13,216,000B共同搜索控制共29,993,216B，再加相同固定图/上层/映射。保留code原始页缓存1907页；删除code/assets/PQscratch并由oracle提供零存储信息后3958页。没有一边保留code一边白加缓存。','','228组正式条件运行全部完成，另有10组小覆盖诊断与独立事件/预算/子集审计。三位agent分别实现与验证适配器、审查oracle与严格界、独立复核队列与合批非单调性，主agent组织验证集选参和保留集运行。所有搜索使用validation；527固定查询没有参与本轮参数选择，但此前已用于负载研究，不是新采集测试集。每个种子重复该经验混合，不是2108个独立新query。','','5%为本轮预先采用的实用继续门槛；配对block区间仅在两边均未见过载的点报告，不包含GPU曲线与HBF模型误差。图/heap/visited控制仍理想化；原评分的decision barrier是实现选择，非HNSW必然依赖。保持原engine不变保证各条件可比，不证明异步、多流或别的batch调度都无效。','','## 工件','','- TABLES.md / aggregate.json / per_seed.csv：全部条件和两个种子。','- paired_uncertainty.json：稳定负载配对block区间。','- oracle_comparison.png：关键条件的p99与容量。','- strict_bounds.json、audit_nonmonotone.json、audit_old_free_score_queue.json：严格界和前提更正。','- ORACLE_CONTRACT.md / PROPOSAL_CONTRACT.md / source/：策略契约与源码。','- coverage_diagnostic/、coverage_retuned/：旧/新参数的逻辑覆盖诊断。','- artifact_manifest.json：远程原始结果、配置及源文件校验和。']
(O/'FINAL_ANALYSIS.md').write_text('\n'.join(lines))
for name in ['ADAPTER_FROZEN.json','PROPOSAL_FROZEN.json','ORACLE_CONTRACT.md','PROPOSAL_CONTRACT.md','strict_bounds.json','audit_nonmonotone.json','audit_old_free_score_queue.json','smoke_audit.json']:
 p=D/name
 if p.exists():shutil.copy2(p,O/p.name)
for folder in ['coverage_diagnostic','coverage_retuned']:
 target=O/folder;target.mkdir(exist_ok=True)
 for name in ['COVERAGE.md','COVERAGE_RETUNED.md','summary.json','audit.json','plan.json']:
  p=D/folder/name
  if p.exists():shutil.copy2(p,target/name)
src=O/'source';src.mkdir(exist_ok=True)
for p in D.glob('*.py'):shutil.copy2(p,src/p.name)
plans=['study/frozen_test_plan.json','study/frozen_future_selection.json','study/protocol.json','study/h2_controls_frozen_plan.json','free_retune/frozen_selection.json','free_retune/frozen_test_plan.json','free_retune/protocol.json','proposal_study/frozen_selection.json','proposal_study/frozen_test_plan.json','proposal_study/protocol.json']
for name in plans:
 p=D/name;target=O/'plans'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
for p in D.glob('*.log'):shutil.copy2(p,O/p.name)
records=[]
for name in ['study/frozen_test_plan.json','study/h2_controls_frozen_plan.json','free_retune/frozen_test_plan.json','proposal_study/frozen_test_plan.json']:
 records+=json.loads((D/name).read_text())['labels']
paths=set()
for lab in records:
 p=D/lab.get('rows_dir','study/rows')/(lab['key']+'.json');assert p.exists();paths.add(p)
 r=json.loads(p.read_text());assert r['result']['host'].startswith('cloudsys')
 assert r['ledger']['incremental_plus_common_search_control_bytes']==29993216
 if r['oracle_metadata'].get('instant_prediction'):assert r['result']['gpu_kind_tasks'].get('score',0)==0 and r['result']['gpu_kind_tasks'].get('prep',0)==0
 assert r['source_sha256'][str(R/'concurrent_analysis/shared_simulator.py')]==hashlib.sha256((R/'concurrent_analysis/shared_simulator.py').read_bytes()).hexdigest()
assert len(paths)==228,len(paths)
paths.update(D.glob('*.py'));paths.update(D/name for name in plans);paths.update((R/'multiquery').glob('*profile.json'));paths.add(R/'concurrent_analysis/shared_simulator.py')
manifest=dict(host=socket.gethostname(),formal_unique_runs=228,formal_label_rows=len(records),raw_root=str(D),files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(paths)])
(O/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
print('report verified',len(paths),'artifacts')
