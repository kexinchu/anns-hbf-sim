from pathlib import Path
import json,statistics
P=Path(__file__).resolve().parent;j=json.loads((P/'summary.json').read_text());s={(x['B'],x['mode'],x['rule']):x for x in j['summary']};c={(x['B'],x['label']):x for x in j['contrasts']}
a=['# v20 结果解释','','本轮只验证正常批次优先的压力规则，未改变预取触发、预算或图搜索语义。GPU二进制复用v18，所有条件重新完整执行。','','## 实际规则动作比开关标签更重要','']
for B in (1,8):
 for mode in (0,8,10):
  x=s[B,mode,0];y=s[B,mode,1]
  a.append(f'- B{B}/m{mode}：旧→新响应 {x["mean_ms"]:.4f}→{y["mean_ms"]:.4f} ms；额外评分作业总数 {round(x["extra_score_jobs"]*64)}→{round(y["extra_score_jobs"]*64)}；新规则实际延后次数 {round(y["deferrals"]*64)}。')
a+=['','若延后次数为0，新规则并未改变评分选择集合，不能将该条件相对旧规则的差异归功于规则；实测GPU服务的变化也会改变是否出现帧压力和小批次。尤其不能把原仲裁组观察到的额外作业消失直接认定为策略收益。','','## 主要干预：B8融合＋按查询仲裁','']
x=s[8,10,0];y=s[8,10,1];base=s[8,0,1];z=c[8,'rule_fair']
a += [f'该条件真正触发新规则：两次重复共{round(y["deferrals"]*64)}次延后。完整响应 {x["mean_ms"]:.4f}→{y["mean_ms"]:.4f} ms。配对差为 {z["delta_ms"]:+.4f} ms，按四个共同到达组聚类的95%区间为 [{z["CI95_ms"][0]:+.4f}, {z["CI95_ms"][1]:+.4f}] ms；两次重复差为 {z["repeat_delta_ms"]} ms。',f'同样新规则下，不预取平均 {base["mean_ms"]:.4f} ms；预取版 {y["mean_ms"]:.4f} ms。该比较直接来自完整执行，没有扣除任何kernel成本。','','资源时间轴：','','| 观察量，μs/query | 旧规则 | 新规则 |','|---|---:|---:|']
for k,label in [('exposed_data_wait','GPU空闲时等需求数据'),('covered_data_wait','GPU忙时等需求数据'),('runnable_gpu_wait','已有可评分工作等待GPU')]:a.append(f'| {label} | {x["parts_us"][k]:.2f} | {y["parts_us"][k]:.2f} |')
a.append(f'| 需求未提交且帧满，可能与上表重叠 | {x["frame_blocked_ps"]/1e6:.2f} | {y["frame_blocked_ps"]/1e6:.2f} |')
a+=['','批次组织的实际计数（每burst）：',f'- GPU作业：{x["burst_gpu_jobs"]:.2f}→{y["burst_gpu_jobs"]:.2f}；GPU批次：{x["burst_gpu_batches"]:.2f}→{y["burst_gpu_batches"]:.2f}；控制批次：{x["burst_control_batches"]:.2f}→{y["burst_control_batches"]:.2f}。',f'- 其中评分批次：{x["burst_score_batches"]:.2f}→{y["burst_score_batches"]:.2f}；合并批次：{x["burst_merge_batches"]:.2f}→{y["burst_merge_batches"]:.2f}。',f'- GPU忙区间：{x["burst_GPU_busy_ps"]/1e9:.4f}→{y["burst_GPU_busy_ps"]/1e9:.4f} ms/burst。它不是个体响应，也不能与等页区间直接相加。']
rr=[]
for rep in (0,1):rr.extend(z for z in json.loads((P/f'resources-b8-r{rep}-p1.json').read_text())['queries'] if z['mode']==10 and z['deferrals'])
if rr:a += ['',f'{len(rr)}条查询执行受到至少一次延后。从首次延后到后续评分的累计窗口平均为 {statistics.mean(z["defer_wait_ps"] for z in rr)/1e6:.2f} μs/受影响查询执行，最大 {max(z["defer_wait_ps"] for z in rr)/1e6:.2f} μs。重复事件不会重复累计重叠窗口。这个数不是全部新增响应损失：旧规则在另一条执行轨迹中也可能等待其他资源。']
a+=['','代码核对确认：旧规则不是先串行执行小作业再执行正常满批。backend.cu中各child graph只依赖共同begin节点，彼此没有串行依赖；小作业与正常作业原本可位于同一个GPU批次并有重叠机会。新规则实际上是从同批提交中删去小作业，移除一个小作业不等于减少同样多的批次耗时。新规则又会推迟对应查询的进度和后续预取信号。现有指标能验证这种代价是否出现，但不能把全部响应差唯一分摊给某几个作业。','','## 判断','']
if y['mean_ms']>=x['mean_ms'] and y['mean_ms']>=base['mean_ms']:a.append('本轮没有测到净收益：即使观察到额外评分作业减少，实际有干预的B8预取条件平均响应仍更慢，也没有超过新规则的不预取基线。保留融合优化，不建议把normal-first设为默认；当前默认仍为关闭。')
else:a.append('是否有净收益应结合上述完整响应、动作次数及配对区间判断，不用额外作业数量代替响应目标。')
a+=['','这验证的是一个具体压力规则在当前工作负载下的表现，不否定所有预取或调度方向。零动作条件的差异以及B8仅四个到达组，限制了对所有变慢原因的精确归因。没有据此启动参数扫描或追加新策略。','','## 验证与边界','','768条完整搜索、768条独立CPU精确重放、640组跨六条件路径一致性对照、432份全burst物理账本和768条资源时间轴。所有平均recall@10≥95%，且最终IDs、需求波次、评分量和轮数匹配；实际结果见FINAL_ACCEPTANCE.json。正常优先与fallback都经过压力测试。','','结果是同一HBF/HBM物理模型与A6000实测GPU服务的协同模拟响应。功能性gather/参数准备、主机模拟器记账仍沿用排除边界；新CPU eligibility检查并未独立标定为生产软件服务。不能称为实际HBF硬件部署墙钟性能。','']
(P/'CONCLUSIONS.md').write_text('\n'.join(a))
