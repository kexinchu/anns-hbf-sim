from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20');s=json.loads((P/'summary.json').read_text());g=s['grouped'];n=s['native'];p=json.loads((P/'native_stage_profile.json').read_text())['summary']
labels=[str(r['batch']) for r in g];x=np.arange(7)
phases=[('gemm','GEMM','#398b75'),('local_top10','cuVS top-k','#7578bd'),('global_merge','Merge','#ad9acd'),('group_pack_prepare','Group/pack','#dfa75c'),('coarse_route','Routing','#74a9ce'),('input_transfer','Input','#b8cbd6'),('result_transfer','Output','#d1d1d1')]
fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
bottom=np.zeros(7)
for key,label,color in phases:
 vals=np.array([r['stages_ms'][key] for r in g]);axs[0,0].bar(x,vals,bottom=bottom,label=label,color=color);bottom+=vals
axs[0,0].set_title('Grouped GEMM + cuVS whole-list top-k');axs[0,0].set_ylabel('Stage latency per batch (ms)');axs[0,0].set_xticks(x,labels);axs[0,0].legend(fontsize=8,ncol=3)
bottom=np.zeros(7)
for key,label,color in phases:
 vals=np.array([100*r['stages_ms'][key]/sum(r['stages_ms'].values()) for r in g]);axs[0,1].bar(x,vals,bottom=bottom,color=color);bottom+=vals
axs[0,1].set_title('Time shares: same operator configuration');axs[0,1].set_ylabel('Share of CUDA event intervals (%)');axs[0,1].set_xticks(x,labels)
for rows,label,color in [(g,'Grouped + cuVS top-k','#398b75'),(n,'Native cuVS IVF-Flat','#c4815d')]:axs[1,0].plot(x,[r['per_query_us'] for r in rows],'-o',label=label,color=color)
axs[1,0].set_xticks(x,labels);axs[1,0].set_ylabel('Amortized endpoint cost (us/query)');axs[1,0].legend();axs[1,0].set_title('Same 4096 queries at every batch size')
axs[1,1].plot(x,[r['gemm_useful_tflops'] for r in g],'-o',label='Useful distance TFLOP/s',color='#398b75');axs[1,1].plot(x,[r['gemm_issued_tflops'] for r in g],'-s',label='Tile work TFLOP/s (includes padding)',color='#7578bd');axs[1,1].set_xticks(x,labels);axs[1,1].set_ylabel('GEMM-stage TFLOP/s');axs[1,1].legend(fontsize=9);axs[1,1].set_title('Padding changes effective throughput')
for ax in axs.flat:ax.set_xlabel('Batch size');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(P/'batch_breakdown.png',dpi=170);fig.savefig(P/'batch_breakdown.svg')
lines=['# cuVS 新选择器与原生 IVF-Flat：batch size 成本拆解','',
 '2026-11-20。全部数据处理、编译依赖调用、计时、统计和绘图均在 cloudsys02 物理GPU1（RTX A6000）远程完成。',
 '', '## 固定条件','',
 'Text2Image10M、D200、IVF4096、inner product、nprobe256、k10、FP32，TF32关闭，32GiB内存上限。两条路径使用相同中心和list成员，允许原生cuVS使用自身交错物理布局。',
 '查询池为4096条独立、内容去重查询，前2048条保留此前测试集；新增查询同样排除原train/validation/test的内容。原始数据GT与此前2048条GPU穷举GT集合完全一致。每个B将同一4096条查询按顺序分成4096/B个batch，每档6遍完整扫描。不同B的总体查询集合完全相同。',
 '分组路径使用原CUTLASS cfg1（CTA 64×128）、carveout50和cuVS distributed capacity32整list选择器。这是固定实现的batch扩展实验，没有按B重调tile，不能把小B的padding开销解释成最优实现的下界。',
 '原生路径为cuVS26.02预编译libcuvs的ivf_flat::search，导入后逐list核对全部10M向量和ID；距离和局部top-k融合，不能独立给出两者耗时。',
 '', '## 普通计时：分组GEMM＋新cuVS整list top-k','',
 '单位ms/batch。CUDA event区间包括该阶段在stream上的工作及发射间隙；分组/打包包括准备、分配及必要同步，不是单一kernel纯执行时间。Endpoint从CPU query输入到CPU top10输出，包含少量区间外主机开销。',
 '', '|B|输入|路由|分组/打包|GEMM|cuVS top-k|合并|输出|完整endpoint|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in g:
 v=r['stages_ms'];lines.append('|'+str(r['batch'])+'|'+'|'.join(f'{v[k]:.3f}' for k in ['input_transfer','coarse_route','group_pack_prepare','gemm','local_top10','global_merge','result_transfer'])+f"|{r['wall_ms']:.3f}|")
lines+=['','## 吞吐、padding与资源','', '|B|摊销us/query|QPS|有效/tile工作|GEMM有效TFLOP/s|GEMM含padding TFLOP/s|Live GiB|Recall@10|','|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in g:lines.append(f"|{r['batch']}|{r['per_query_us']:.2f}|{r['qps']:.0f}|{r['useful_fraction']*100:.2f}%|{r['gemm_useful_tflops']:.2f}|{r['gemm_issued_tflops']:.2f}|{r['live_bytes']/2**30:.2f}|{r['recall']:.8f}|")
lines+=['', '所有已检查batch的最终top10集合与B2048参考一致。Live是实际分配量，不是pool reservation，也不是包含所有CUDA上下文的进程总占用；原始结果同时保留reserved和cudaMemGetInfo。不同B的摊销成本不是单请求响应时间。',
 '', '## 原生cuVS：普通计时','', '|B|输入ms|search ms|输出ms|完整endpoint ms|摊销us/query|Recall@10|','|---:|---:|---:|---:|---:|---:|---:|']
for r in n:
 v=r['stages_ms'];lines.append(f"|{r['batch']}|{v['input_transfer']:.3f}|{v['native_search']:.3f}|{v['result_transfer']:.3f}|{r['wall_ms']:.3f}|{r['per_query_us']:.2f}|{r['recall']:.8f}|")
lines+=['','## 原生cuVS内部：Nsight Systems独立采集','',
 '每档B独立采集一遍完整4096查询池，以NVTX逐batch范围关联CUDA kernel。以下为profile运行的平均kernel duration（ms/batch），不是用比例推算普通计时。它们不应直接与上表普通运行endpoint强行相加。扫描阶段融合距离与局部选择；后处理阶段保留官方kernel边界。',
 '', '|B|中心GEMM|选list|chunk准备|扫描＋局部top-k|结果后处理|其他kernel|','|---:|---:|---:|---:|---:|---:|---:|']
for r in p:lines.append('|'+str(r['batch'])+'|'+'|'.join(f'{r[k]:.4f}' for k in ['coarse_gemm','route_topk','prepare_chunks','scan_fused_distance_topk','postprocess','other_kernels'])+'|')
lines+=['', '## 本轮瓶颈判断','',
 '分组路径：B64/128/256的GEMM占endpoint约87–89%，但有效/tile工作只有6.3%/11.6%/22.6%。因此小batch首先暴露固定tile的padding代价，不能直接归因为有效距离计算触及硬件极限。B2048/4096的GEMM仍占约69%，cuVS top-k加合并已占约23%/25.5%；有效工作比例提升至77.1%/85.9%。',
 'B2048→4096的摊销成本从23.26降至21.29 us/query，吞吐约增加9.2%，但batch endpoint从47.63增至87.22 ms。较大batch仍受益，但边际吞吐收益明显变小。',
 '原生cuVS：所有B均由融合扫描主导；摊销endpoint约654–673 us/query，扩大batch基本没有改变此路径的单位查询成本。这里定位的是原生26.02默认IVF-Flat路径，不推广到cuVS所有算法或未来版本。',
 '', '## 证据边界','',
 '- 这是GPU-resident retrieval，不含embedding、排队、索引构建、HBF读取。不能据此宣称瓶颈已切换到HBF。',
 '- 本轮阶段计时定位耗时主导部分，不独立证明所有B都受FMA发射或DRAM带宽限制。此前B2048原生cuVS的NCU约96.4% DRAM峰值证据来自单独实验；本轮不把它复制成其他B的硬件实测。',
 '- 总体recall按相同4096查询汇总；每个batch的recall会随查询内容变化。重复扫描的均值及p95只描述该固定查询池和运行条件，不是生产排队p99。B4096仅6次普通计时，p95不宜作为稳定尾延迟结论。',
 '- 所有配置保持同算子与tile；若小batch受padding影响，后续应加入成熟的shape dispatch对照，不能把固定tile结果称为不可避免的算法开销。',
 '', '## 可查看工件','',
 '- batch_breakdown.png / .svg：阶段堆叠、时间占比、每查询成本和有效/实际tile吞吐。',
 '- grouped_summary.csv、native_summary.csv、native_stage_profile.csv：完整可复用表。',
 '- grouped_results.json、native_results.json：逐batch原始阶段、内存和质量记录。',
 '- native_timeline.nsys-rep：Nsight Systems GUI打开后搜索native_B64等NVTX范围，可查看完整CUDA timeline。',
 '- native_timeline.sqlite、parse_timeline.py：可复现kernel阶段归属和聚合。',
 '- data_manifest.json、queries4096.npz、各B答案：查询来源、去重与正确性证据。']
(P/'README.md').write_text('\n'.join(lines)+'\n')
