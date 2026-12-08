from pathlib import Path
import json
p=Path(__file__).resolve().parent;j=json.loads((p/'summary.json').read_text());s=j['summary'];c=j['contrasts']
def x(B,m):return s[f'B{B}_m{m}']
def ms(B,m):return x(B,m)['latency_ps']/1e9
def interval(B,k):
 z=c[f'B{B}_{k}'];return f"{z['delta_ms']:+.4f} ms，按到达组聚类的95%区间 [{z['arrival_group_CI95_ms'][0]:+.4f}, {z['arrival_group_CI95_ms'][1]:+.4f}] ms"
a=['# v18 结论与证据界限','','完成两项独立消融和组合；所有延迟都来自重新执行完整搜索。下列差值仅比较已跑结果，没有从旧延迟扣除假想开销。','','## 1. 融合信号与抑制空通知','']
for B in (1,8):
 o=x(B,6);f=x(B,8)
 a.append(f'- B{B}：{ms(B,6):.4f} → {ms(B,8):.4f} ms，变化 {interval(B,"signal_only")}。非距离信号服务 {o["signal_cost_ps"]/1e6:.2f} → {f["signal_cost_ps"]/1e6:.2f} μs/query；邮箱发布 {o["notifications"]:.2f} → {f["notifications"]:.2f} 次/query。')
a+=['','该实现把提取融合进必要的缓存推进kernel，减少一次独立kernel发起；无新候选页时不写映射邮箱、不做对应system fence。空信号的GPU归约仍实际执行并计时。服务分项包含原有必要推进，不能全部算成预取增量。CPU端仅复用既有完成同步，不声称测量了生产系统中断处理成本。','','## 2. 为什么 B8 排队，以及改了是否有用','','旧实现要求所有查询的需求队列都空才发起预取。新实现按查询轮转，在本查询需求队列为空时允许其预取，即使别的查询还有需求；仍不增加总帧数或每查询预测预算。它修复的是跨查询阻塞，并不保证预取不会拖慢其他查询。','']
o=x(8,6);f=x(8,9)
a+= [f'- B8 排队到需求出现才提升的预测页：{o["queued_promotions"]:.2f} → {f["queued_promotions"]:.2f}/query；需求时已就绪页：{o["ready_hits"]:.2f} → {f["ready_hits"]:.2f}/query。新策略实际跨查询发起 {f["fair_grants"]:.2f} 次/query。',f'- 但完整响应为 {ms(8,6):.4f} → {ms(8,9):.4f} ms，变化 {interval(8,"admission_only")}。发起率提升没有转化为稳定净延迟收益。',f'- B1 新增让行次数为 {x(1,9)["fair_grants"]:.0f}；其 {interval(1,"admission_only")} 是负对照结果，不能归功于跨查询仲裁。','','`queue-example.json`保留同一查询、同一波次、同一源节点的具体页面：旧版排队到需求才提交，新版在需求前就绪。其中一个例子的完整查询反而更慢，另一个更快。这些例子证明机会变化，不把两个执行中的绝对时间差当单页因果收益。','','## 3. 为什么提前到达仍不够','']
for m,label in [(0,'不预取'),(6,'旧预取'),(8,'仅融合'),(9,'仅仲裁'),(10,'组合')]:
 z=x(8,m);a.append(f'- B8 {label}：GPU作业 {z["burst_gpu_jobs"]:.2f}/burst，GPU忙区间 {z["burst_GPU_busy_ps"]/1e9:.4f} ms/burst，HBF在途区间 {z["burst_HBF_outstanding_ps"]/1e9:.4f} ms/burst，与GPU重叠 {z["burst_overlap_ps"]/1e9:.4f} ms/burst。')
a+=['','这些是burst区间统计，不能相加得到个体响应，也不能把HBF非重叠部分全部归因于关键路径。它们说明已有重叠很强；早到页数不是剩余关键等待的直接度量。',f'各组需求页约 {x(8,0)["pages"]:.2f}/query、轮数 {x(8,0)["rounds"]:.2f}，运输预取不减少必需评分工作或导航轮次。仅仲裁组多出 {x(8,9)["discarded"]:.2f} 个无效读取/query，平均评分作业也增加。全局帧压力使部分评分提前以短批次执行；这是实际代价证据，但不足以把全部延迟差唯一归因于这一项。','','## 4. 组合与不预取基线','']
for B in (1,8):a.append(f'- B{B}：不预取 {ms(B,0):.4f} ms，组合 {ms(B,10):.4f} ms；组合相对不预取 {interval(B,"both_vs_none")}；组合相对仅融合 {interval(B,"admission_after_fusion")}。')
a+=['','结论应区分“优化了预取实现”和“预取胜过不预取”。本次更支持保留融合与空通知抑制作为实现优化；不据此把新的仲裁设为默认，更不宣称预取已经取得净系统收益。下一步若研究预取价值，应定位真正未被覆盖的需求等待及短批次资源竞争，不再用提前就绪页数替代响应目标。','','## 验证与适用范围','','640条完整搜索和512组相对不预取的路径比较；结果IDs、需求波次hash、需求页数、评分工作量、轮次、recall逐查询一致。20份首burst物理账本和运行期断言检验时序/资源守恒；四类压力测试不计入性能均值。详见FINAL_ACCEPTANCE.json。','','只覆盖32个历史查询、两次重复；B8只有4个共同到达组，区间仅作这一小样本内的描述。GPU服务实测于A6000，HBF读取、HBM可见性和读算重叠由原物理模拟器驱动。功能性gather、参数准备、主机事件记账保持原排除边界，CPU仲裁未单独标定。结论不等同于真实HBF部署墙钟性能或稳态吞吐。','']
(p/'CONCLUSIONS.md').write_text('\n'.join(a))
