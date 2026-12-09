from pathlib import Path
import socket,json,hashlib
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote only')
import numpy as np
R=Path(__file__).resolve().parent
D=json.loads((R/'factor_screen_256.json').read_text())
def values(layout,name):
    entry=D[layout][name];rows=json.loads(Path(entry['rows_file']).read_text())['rows']
    return np.array([x['time_us'] for x in rows]),rows

def contrast(layout,terms):
    delta=None
    for name,weight in terms.items():
        a,_=values(layout,name);delta=a*weight if delta is None else delta+a*weight
    rng=np.random.default_rng(184071);b=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(2000)])
    return {'mean_us':float(delta.mean()),'paired_ci95_us':[float(x) for x in np.quantile(b,[.025,.975])]}

result={'host':HOST,'queries':256,'split':'post-hoc diagnostic prefix256; not new confirmation','layouts':{}}
lines=['# 免费评分残余：条件 oracle 分解','', '固定原16 MiB PQ8t占用（8 B/vector、1976 raw-cache pages、pin=0、window=128）、原Gorder/Porder bank映射、同256 query、同wave-entry与共同exact-distance F(n)。所有代码/参数/状态资源不变，评分与prep设零只是本节条件假设；sense、整页传输、credits、bank buffer与错误预取仍付费。这是旧fresh前256的事后机制诊断，独立确认由另一个冻结实验完成。','', '不会把下面的条件效应相加成百分比分账。父排序、宽度、ready分支、页用途、页顺序和bank调度会互相改变预取完成时间及cache状态。']
for layout in ('gorder','porder'):
    out={};result['layouts'][layout]=out
    tests={'conditional_gap':{'free':1,'conditional_full':-1},'next_parent_at_k2':{'free':1,'perfect_parent_k2':-1},'page_membership_fixed_pq_k2':{'free':1,'pq_k2_filter':-1},'joint_parent_and_filter':{'free':1,'next_k2_filter':-1},'parent_filter_interaction':{'perfect_parent_k2':1,'pq_k2_filter':1,'free':-1,'next_k2_filter':-1},'pq_width_2_to8':{'free':1,'pq_k8':-1},'future_parent_width_2_to4':{'future_k2':1,'future_k4':-1},'same_full_union_filter_gate_on':{'allunion_gate1_filter0_original':1,'allunion_gate1_filter1_original':-1},'deadline_after_filter_gate_on':{'allunion_gate1_filter1_original':1,'allunion_gate1_filter1_deadline':-1},'deadline_after_filter_gate_off':{'allunion_gate0_filter1_original':1,'allunion_gate0_filter1_deadline':-1},'gateoff_top2_no_queue':{'free':1,'pq_k2_gateoff_filter0':-1},'gateoff_top2_with_queue':{'pq_k2_queue8':1,'pq_k2_queue8_gateoff':-1},'queue_coverage_given_gateoff':{'pq_k2_gateoff_filter0':1,'pq_k2_queue8_gateoff':-1}}
    for name,terms in tests.items():
        if all(k in D[layout] for k in terms):out[name]=contrast(layout,terms)
    lines+=['',f'## {layout}：局部四格与关键条件效应','', '|对照（正数=节省）|均值us|配对95%CI us|','|---|---:|---|']
    for name,z in out.items():lines.append(f"|{name}|{z['mean_us']:.3f}|[{z['paired_ci95_us'][0]:.3f}, {z['paired_ci95_us'][1]:.3f}]|")
    lines+=['','|策略|延迟us|sense/query|错误预取pages/query|ready波/query|有用候选因window未admit次数/query|','|---|---:|---:|---:|---:|---:|']
    keys=['ordinary','free','perfect_parent_k2','pq_k2_filter','next_k2_filter','pq_k4','pq_k8','future_k2','future_k4','future_kall','pq_k2_gateoff_filter0','next_k2_gateoff_filter0','pq_k2_queue8','pq_k2_queue8_gateoff','next_k1_queue8_gateoff','allunion_gate1_filter1_original','allunion_gate1_filter1_deadline','allunion_gate0_filter1_original','conditional_full']
    for name in keys:
        if name not in D[layout]:continue
        s=D[layout][name]['summary'];lines.append(f"|{name}|{s['time_us']:.3f}|{s['senses']:.2f}|{s['wrong_prefetch']:.2f}|{s['ready_waves']:.2f}|{s['useful_omitted_window']:.2f}|")
    _,anchor=values(layout,'free');reference=[np.asarray(x['ready_labels'],bool) for x in anchor]
    readiness={}
    for name in keys:
        if name not in D[layout]:continue
        _,rows=values(layout,name);flips=sum(np.count_nonzero(ref!=np.asarray(row['ready_labels'],bool)) for ref,row in zip(reference,rows));total=sum(len(x) for x in reference)
        readiness[name]={'flip_fraction_vs_fixed_free_reference':flips/total,'ready_waves_per_query':D[layout][name]['summary']['ready_waves']}
    out['reference_readiness']=readiness
lines+=['','## 应如何解读','', '1. 真next-parent oracle只把立即下一parent提升首位，第二位保持原PQ排序；仅在当前queue-min/frontier集合中选，未暴露节点不能凭空获得地址。每query只有初始化波不具备该地址；增加其余queue候选找回的nextparent次数为零。完整未来parent排序是另一种更强信息：知道后续首次pop顺序。未pop节点默认仍以原PQ顺序补足K，不隐式drop；drop-never是单独screen factor。','', '2. 固定top2的future-page filter只删将来从不访问的物理4KB页，同页其他vector将来访问仍保留。它绝不是补做普通visited过滤——原邻居列表已经排除当前visited/upper。固定top2删错页的延迟收益小，不能解释全部残余。','', '3. 更大的候选集合与future-use筛选组合收益大；盲目加宽会带来大量错误sense。future first-use顺序把never-needed放尾部，window受限时本身也会起软筛选作用。因此真正隔离“有用页间排序”的对照是先固定filter后的union，再比较原顺序与deadline顺序。K=all也不消除排序：每波/在途window仍有限。','', '4. ready gate不是单纯停止预测：它把top2切换成queue8。只关gate会失去queue覆盖，甚至免费评分也更慢；保持queue8再补预测则可能改善。Gate/coverage强交互，不能把关gate或“免费预测上界”直接当可实现收益。真实GPU预测常慢于mandatory F(n)，所以在ready波跳过额外评分有实际理由。','', '5. ready集合随反事实cache时序变化。所有CI基于相同query的总延迟配对；不把每种policy自己挑出的non-ready子集直接比较为相同总体。JSON保留相对固定free-reference逐波ready标签的flip统计。window遗漏是每波候选机会计数，同一页可能重复出现，并非独立漏页数；已resident/outstanding的页单独归为covered。','', '6. hardware_attribution.json另报告bank sense并行/slots反事实。在同条件free-to-page-oracle差距上，bank/slots只能解释约4.5–5.9us，绝大部分残余仍在选择/覆盖/时机组合。这不是可与本表主效应直接相加的独立贡献。','', '7. 免费K4/K8的改善不等于真实收益：后续远端实测K4/K8为2.679/3.629us，验证最优仍约165.36/166.07us，慢于调优普通预取。因果两阶段candidate及新的独立确认由独立artifact报告，不混入本oracle诊断。']
(R/'factor_attribution.json').write_text(json.dumps(result,indent=2));(R/'FACTOR_ATTRIBUTION.md').write_text('\n'.join(lines)+'\n')
try:
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
 for ax,layout in zip(axs,['gorder','porder']):
  for parent,label in [('pq','PQ rank'),('future','Full future-parent rank')]:
   names=[('free' if parent=='pq' and k==2 else f'{parent}_k{k}') for k in [1,2,4,8,'all']]
   if all(n in D[layout] for n in names):ax.plot(range(5),[D[layout][n]['summary']['time_us'] for n in names],marker='o',label=label)
  ax.axhline(D[layout]['conditional_full']['summary']['time_us'],color='black',linestyle='--',label='Conditional page oracle')
  ax.set_xticks(range(5),['1','2','4','8','all']);ax.set_xlabel('Parent breadth K (same ready queue8 branch)');ax.set_title(layout);ax.grid(alpha=.2)
 axs[0].set_ylabel('Modeled search latency, free scoring (us)');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(R/'factor_width.png',dpi=180);fig.savefig(R/'factor_width.pdf')
except ImportError:pass
print('FACTOR_ATTRIBUTION_WRITTEN',len(D['gorder']),len(D['porder']))
