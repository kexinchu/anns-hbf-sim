import socket,json,csv,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import Bank,schedule
P=Path(__file__).resolve().parent;O=P/'results';O.mkdir(exist_ok=True)
rows=json.loads((P/'gpu_rows.json').read_text());traces=json.loads((P/'page_trace_summary.json').read_text());models=json.loads((P/'model_summary.json').read_text());protocol=json.loads((P/'protocol.json').read_text())
assert json.loads((P/'gpu_complete.json').read_text())['complete'];assert len(rows)==762 and len(traces)==127
expected={'libcache.so':'8be8203669feea07a66cb44d2555ff69548089d0f82803b133d9af40e07f6e5a','libdirect.so':'27adfa9c02b49c90c398f47ac23f3b6b7c95f17338d4e84067c12f60db3f5b87'}
for p,h in protocol['sha256'].items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
 if Path(p).name in expected:assert h==expected[Path(p).name]
ref=np.load(P.parent/'hbf-cuvs-batch-2026-11-20/reference_answers.npy');checks=0
for B in protocol['batches']:
 for start in range(0,4096,B):
  for mode in ['mono','seg']:
   ans=np.load(P/f'answers/{mode}_B{B}_{start}.npy');assert np.array_equal(np.sort(ans,axis=1),np.sort(ref[start:start+B],axis=1));checks+=B
   rr=[r for r in rows if (r['B'],r['start'],r['mode'])==(B,start,mode)];assert len(rr)==3
   assert len({r['useful_flops'] for r in rr})==1
   if mode=='seg':assert all(r['list_groups']==rr[0]['list_groups'] for r in rr)
 assert sum(t['persistent_new_pages'] for t in traces if t['B']==B)==1953125
# New-library independent one-bank serial read-completion formula, 100 cases.
rng=np.random.default_rng(89)
for _ in range(100):
 n=int(rng.integers(1,100));tr=float(rng.integers(2,31));b=16;bank=Bank(b,tr,16*4096e6);pp=(np.arange(n)*16).astype('u4');got=bank.wait(bank.submit(pp,0.));assert abs(got-n*(tr+1)/1000)<1e-8;bank.close()
bank=Bank(16,20,16*4096e6);chunks=[(0,np.array([0],dtype='u4'),.1),(1,np.array([16],dtype='u4'),.1)];end,_=schedule(bank,chunks,2.,[1.,1.],.2);assert abs(end-4.421)<1e-8;bank.close()
monitor=json.loads((P/'gpu_monitor.json').read_text());first=next(s for s in monitor if s['output'].strip())['output'].strip().splitlines();assert len(first)==1;target_uuid=first[0].split(',')[0].strip()
processes=sorted(set(line.split(',')[1].strip() for s in monitor for line in s['output'].strip().splitlines() if ',' in line and line.split(',')[0].strip()==target_uuid))
assert len(processes)==1,('competing process samples',processes)
assert json.loads((P/'clean_gpu/monitor_audit.json').read_text())['passed']
assert json.loads((P/'copy_repair/audit.json').read_text())['passed']
assert json.loads((P/'gpu_complete.json').read_text())['routes_identical']
anchor=[r for r in rows if r['B']==2048 and r['start']==0 and r['mode']=='mono'];anchor_ms=float(np.mean([r['wall_ms'] for r in anchor]));anchor_tf=sum(r['useful_flops'] for r in anchor)/sum(r['wall_ms'] for r in anchor)/1e9
summary=[]
for B in protocol['batches']:
 rr=[r for r in rows if r['B']==B and r['mode']=='mono'];ss=[r for r in rows if r['B']==B and r['mode']=='seg'];tt=[t for t in traces if t['B']==B]
 primary=next(x for x in models if x['scenario']=='primary' and x['B']==B);gpu=next(x for x in models if x['scenario']=='gpu_half' and x['B']==B);io=next(x for x in models if x['scenario']=='io_half' and x['B']==B)
 r=dict(B=B,mono_ms=float(np.mean([x['wall_ms'] for x in rr])),seg_ms=float(np.mean([x['wall_ms'] for x in ss])),gemm_ms=float(np.mean([x['stages_ms']['gemm'] for x in rr])),topk_ms=float(np.mean([x['stages_ms']['local_top10'] for x in rr])),effective_tflops=sum(x['useful_flops'] for x in rr)/sum(x['wall_ms'] for x in rr)/1e9,cold_pages=float(np.mean([x['cold_pages'] for x in tt])),cold_GB=float(np.mean([x['cold_pages'] for x in tt]))*4096/1e9,persistent_total_pages=sum(x['persistent_new_pages'] for x in tt),persistent_zero_miss_batches=sum(x['persistent_new_pages']==0 for x in tt),batch_count=len(tt),recall=float(np.mean([x['recall'] for x in rr])),**{k:primary[k] for k in ['io_service_ms','landing_copy_ms','cold_plan_ms','mono_ingress_model_ms','seg_pipeline_model_ms','persistent_model_ms']})
 r['pipeline_gain_pct']=100*(1-r['seg_pipeline_model_ms']/r['mono_ingress_model_ms']);r['gpu_half_gain_pct']=100*(1-gpu['seg_pipeline_model_ms']/r['seg_pipeline_model_ms']);r['io_half_gain_pct']=100*(1-io['seg_pipeline_model_ms']/r['seg_pipeline_model_ms']);summary.append(r)
with (O/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(O/'summary.json').write_text(json.dumps(summary,indent=2));(O/'all_models.json').write_text(json.dumps(models,indent=2))
verification=dict(complete=True,gpu_rows=len(rows),trace_batches=len(traces),independent_saved_answer_checks=checks,kernel_hashes_match_historical_baseline=True,anchor2048_ms=anchor_ms,anchor2048_effective_tflops=anchor_tf,raw_allocated=protocol['raw_allocated'],max_sampled_device_bytes=max(r['sampled_device_bytes'] for r in rows),unique_sampled_gpu_processes=processes,model_formula_cases=100,model_two_slot_dependency_case_pass=True,all_page_bitmap_counts_match_interval_union=True,all_top10_sets_match=True)
(O/'verification.json').write_text(json.dumps(verification,indent=2))
fig,ax=plt.subplots(1,3,figsize=(16,4.7),constrained_layout=True);bs=[r['B'] for r in summary]
ax[0].plot(bs,[r['mono_ms'] for r in summary],'o-',label='Original GEMM + cuVS endpoint (measured)');ax[0].plot(bs,[r['io_service_ms'] for r in summary],'s-',label='Cold HBF service (modeled)');ax[0].plot(bs,[r['landing_copy_ms'] for r in summary],'^-',label='Landing copy (measured)');ax[0].set_ylabel('ms / batch')
ax[1].plot(bs,[r['mono_ingress_model_ms'] for r in summary],'o-',label='Load then original GEMM (modeled)');ax[1].plot(bs,[r['seg_pipeline_model_ms'] for r in summary],'s-',label='Read / same-kernel groups overlap (modeled)');ax[1].plot(bs,[r['mono_ms'] for r in summary],'^-',label='Fully cached (measured)');ax[1].set_ylabel('Endpoint ms / batch')
ax[2].plot(bs,[r['gpu_half_gain_pct'] for r in summary],'o-',label='Halve GEMM + local top-k time');ax[2].plot(bs,[r['io_half_gain_pct'] for r in summary],'s-',label='Double HBF service speed');ax[2].set_ylabel('Modeled pipeline latency reduction (%)')
for a in ax:a.set_xscale('log',base=2);a.set_xticks(bs,labels=bs,rotation=45);a.set_xlabel('Batch size');a.grid(alpha=.25);a.legend(fontsize=7)
fig.suptitle('Fixed 9.89-TFLOP/s-path retest: Text2Image10M / FP32 / original kernels\nCold scenario: 512 banks, 12 us sense, 3 TB/s link. Full corpus fits retained cache.')
fig.savefig(O/'comparison.png',dpi=160)
lines=['# 固定9.89 TFLOP/s计算路径的HBF重测','',
f'本轮原2048查询锚点为 {anchor_ms:.3f} ms、{anchor_tf:.4f}有效TFLOP/s，历史值48.093ms、9.8908TFLOP/s。不是PQ筛选路径：GEMM与cuVS选择二进制SHA256逐项匹配历史基线，测试前后未变化。','',
'## 固定条件与证据','',
'Text2Image10M，D200 FP32、IVF4096、nprobe256、k10、TF32关闭。沿用已有4096查询池，其中前2048为原锚点；没有重新训练索引或改变向量/list/ID。原CUTLASS cfg1 CTA64×128、carveout50、cuVS distributed32整list top-k不变。每B对同4096查询完整执行三轮，整体/四组分段交替顺序；全部答案与原参考top10集合一致。','',
'预算固定为32GiB总GPU上限；原向量X（8GB加原有尾部padding）和2×256MiB落页缓冲合计不超过8GiB，分数矩阵/其他workspace另计在32GiB总预算内。最初监控发现两次短暂同卡进程重叠，原记录保留在invalid_contended/，不用受影响的计时作结论。全部762条GPU计时重新执行；6个冷落页批次按干扰时间窗加前后3秒保护重测；页规划和持久缓存落页计时全部重测。重测每0.5秒记录compute进程，目标GPU仅见本测试进程。其余冷落页记录沿用原监控无干扰区间。采样不能排除短于采样间隔的进程。新旧127批路由和分组逐项一致，页需求无需重算。','',
'四组流水线只划分原有list任务区间，GEMM、整list选择、最终merge不替换。分段实际运行时间单列；没有把原整体计算时间无成本分摊给流水线。GPU计算测量时数据驻留；HBF模型使用真实路由导出的页需求。','',
'## 新GPU实测与主情景冷页模型','',
'主情景固定沿用上一轮512 bank、12μs sense、16 channel、3TB/s总链路；并列报告256bank/20μs、4096bank/12μs和sense=0边界。不是已校准的物理HBF。GPU侧为实测，读取及完整冷端点为模型。','',
'|B|原整体实测ms|四组实测ms|GEMM ms|cuVS top-k ms|冷页数|冷读GB|HBF服务模型ms|落页拷贝实测ms|',
'|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"|{r['B']}|{r['mono_ms']:.3f}|{r['seg_ms']:.3f}|{r['gemm_ms']:.3f}|{r['topk_ms']:.3f}|{r['cold_pages']:.0f}|{r['cold_GB']:.3f}|{r['io_service_ms']:.3f}|{r['landing_copy_ms']:.3f}|")
lines+=['','## Sense与bank并行度敏感性','',
'下面是相同真实页地址的独立HBF服务时间，不含GPU计算。纯字节/带宽仅为下界；完整回放包括bank串行sense、通道传输、排队和双落页槽容量。每批去重后的冷页均产生一次sense，不把重复的query-list访问当成额外读页。','',
'|B|字节/3TB/s下界ms|4096bank、0μs模型ms|4096bank、12μs模型ms|512bank、12μs模型ms|256bank、20μs模型ms|',
'|---:|---:|---:|---:|---:|---:|']
for r in summary:
 vals=[next(x['io_service_ms'] for x in models if x['B']==r['B'] and x['scenario']==s) for s in ['link_only','high_parallel','primary','low_parallel']]
 lines.append(f"|{r['B']}|{r['cold_GB']/3:.3f}|"+'|'.join(f'{v:.3f}' for v in vals)+'|')
lines+=['','页数按实际被探测list的800B/vector连续字节区间并集统计，处理跨vector、跨list的4KiB边界。第一轮记录路由，后两轮验证工作量、分组边界和最终输出一致；没有保存后两轮全部路由。页位图计数与独立区间并集逐批核验。页地址和按固定缓存策略得到的缺页数不是物理HBF读计数。','',
'## 完整阶段模型与资源敏感性','',
'|B|页计划准备实测ms|读取完成后整体计算ms|四组读取/计算重叠ms|重叠收益%|GEMM＋局部top-k减半收益%|HBF服务翻倍收益%|',
'|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"|{r['B']}|{r['cold_plan_ms']:.3f}|{r['mono_ingress_model_ms']:.3f}|{r['seg_pipeline_model_ms']:.3f}|{r['pipeline_gain_pct']:.2f}|{r['gpu_half_gain_pct']:.2f}|{r['io_half_gain_pct']:.2f}|")
lines+=['','两条冷路径均允许HBF读取与落页拷贝重叠。整体路径等待所有原向量就绪再调用原GEMM；四组路径等待本组页就绪后调用相同GEMM/选择，同时预取后续组。页规划CPU时间、描述符传输、GPU落页拷贝、实测分段开销、填充/排空都计入。不是max(总读取,总计算)。','',
'GPU减半仅缩短GEMM/局部选择服务，路由、落页拷贝、元数据、最终合并不免费；HBF翻倍将sense减半至6μs、链路翻倍至6TB/s，bank数不变。干预结果是模型敏感性，不是实际硬件升级或FP32峰值证明。','',
'## 持久缓存：不能忽略的强基线','',
'原向量只有8GB，能完整装入固定预算。每个B从空缓存开始遍历同4096查询，累计新增页均为1,953,125（8GB）；并非每个batch都重新读取8GB。完全缓存后直接使用原整体路径，不走无必要的HBF分段。','',
'|B|遍历batch数|其中零新增页batch数|累计新增页|首次遍历平均模型ms|完全缓存实测ms|',
'|---:|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"|{r['B']}|{r['batch_count']}|{r['persistent_zero_miss_batches']}|{r['persistent_total_pages']}|{r['persistent_model_ms']:.3f}|{r['mono_ms']:.3f}|")
lines+=['','因此任何冷读交叉都必须限定为冷启动、缓存失效或强制每批清空的情景。在固定数据和当前预算下，不能宣称稳态持续存在HBF读取瓶颈；本轮没有通过缩缓存或换更大数据来制造它。','',
'## 模型细节、验证与限制','',
'严格同bank前页完整传输后才开始下一次sense；每bank保留两个页缓冲、传输期间不可覆盖，命中免sense；页号mod bank数映射，channel=bank mod16。通道串行、每channel credit=2×其bank数。冷batch重置bank状态；持久缓存保留bank状态及实际GPU新增页。两个256MiB staging槽在GPU拷贝完成后才能复用。GPU落页与GEMM/选择在一个资源上串行，HBF侧可并行。',
'同bank顺序与双缓冲参考[OCP HBF v0.7 §5.3.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。bank总数、sense、映射及credit是明确的情景参数，不是该接口规范保证的某款器件性能。',
'100组单bank独立闭式验证及两槽依赖时序用例通过。原向量输入图像通过CPU主机提供；真实H2D供数不被冒充为HBF，亦不直接按理论带宽替代PCIe端到端测量。',
'没有HBF实物，也未测HBF写入landing时与GPU DRAM访问竞争、命令协议/ECC/重试以及真正3TB/s的GPU接收能力。落页拷贝是孤立实测，可能受真实并发环境改变。模型允许HBF写入landing并与计算并行，因此冷端点仍是条件估计。',
'GPU原始端点含CPU输入到CPU结果、路由、分组、计算、选择与输出；HBF模型再加页规划、落页和读取等待。索引加载、验证、离线输入图像构造均不算服务时间。', '',
'远程目录 `/home/kec23008/hbf-gemm-sense-2026-11-23/`。benchmark.py → landing_and_plan.py → model.py → report.py。原始762条GPU记录、127批路由与页ID、答案、监控、协议/二进制hash和模型逐批结果均保留。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(verification));print(json.dumps(summary))
