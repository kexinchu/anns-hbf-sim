from pathlib import Path
import json,csv,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/home/kec23008/hbf-page-bottleneck-2026-11-20');data=json.loads((P/'results.json').read_text());s=data['summary'];d=np.load('/home/kec23008/hbf-cutlass-2026-11-19/test2048.npz')
starts=d['offsets'][:-1]*800//4096;stops=((d['offsets'][:-1]+d['sizes'])*800+4095)//4096;total=1953125;checked=0
for B in [64,128,256,512,1024,2048,4096]:
 routes=np.load(P/f'routes_B{B}.npy')
 for r in [r for r in data['batches'] if r['batch']==B]:
  lo=r['query_offset'];lists=np.unique(routes[lo:lo+B]);diff=np.zeros(total+1,np.int16)
  np.add.at(diff,starts[lists],1);np.add.at(diff,stops[lists],-1)
  mask=np.cumsum(diff[:-1])>0;pages=np.flatnonzero(mask);hist=np.bincount(pages%256,minlength=256)
  assert len(pages)==r['unique_pages']
  assert int(hist.max())==r['max_bank_pages'] and int(hist.min())==r['min_bank_pages']
  checked+=1
(P/'independent_page_audit.json').write_text(json.dumps(dict(method='Dense page coverage difference-array independent of interval merging; explicit page IDs modulo banks',batches_checked=checked,all_page_counts_match=True,all_bank_extrema_match=True),indent=2))
fig,axs=plt.subplots(1,3,figsize=(16,4.6),layout='constrained');x=np.arange(7);labels=[str(r['batch']) for r in s]
axs[0].plot(x,[r['page_bytes']/1e9 for r in s],'-o',label='Batch-coalesced cold bytes',color='#398b75');axs[0].set_ylim(0,9);axs[0].set_ylabel('GB / batch');axs[0].set_title('Distinct-page demand saturates near 8 GB')
axs[1].plot(x,[r['gpu_score_select_ms'] for r in s],'-o',label='Measured GPU scoring + selection',color='#398b75')
for bw,col in [(100,'#c47d61'),(384,'#8674b9'),(1000,'#79a9c5')]:axs[1].plot(x,[r['effective_bandwidth_service_ms'][str(bw)] for r in s],'--s',label=f'Modeled read at {bw} GB/s',color=col)
axs[1].set_ylabel('ms / batch');axs[1].set_title('Conditional GPU vs HBF service');axs[1].legend(fontsize=8)
threshold=np.array([r['break_even_effective_GBs'] for r in s]);axs[2].plot(x,threshold,'-o',color='#555555');axs[2].fill_between(x,threshold,1000,alpha=.18,color='#398b75',label='GPU stage dominates (conditional)');axs[2].fill_between(x,0,threshold,alpha=.18,color='#c47d61',label='HBF read dominates');axs[2].set_ylim(0,1000);axs[2].set_ylabel('Achieved cold-page bandwidth (GB/s)');axs[2].set_title('Bandwidth needed to keep up with GPU');axs[2].legend(fontsize=8)
for ax in axs:ax.set_xticks(x,labels);ax.set_xlabel('Batch size');ax.grid(axis='y',alpha=.2)
fig.savefig(P/'bottleneck.png',dpi=170);fig.savefig(P/'bottleneck.svg')
lines=['# HBF页需求与batch瓶颈分界','',
 '**证据分类：页需求来自真实IVF路由的远程重放统计；GPU耗时取上一轮A6000实测；HBF时间全部是条件模型/资源下界，没有HBF硬件实测。**',
 '', '## 主场景与边界','',
 '- 同4096条查询、IVF4096、nprobe256、D200 FP32、k10。原向量按现有list顺序连续存放，800B/vector，基址0；4KiB页，可跨向量/跨list边界，不假定每向量独占页。',
 '- 中心、list元数据和原向量ID保留在GPU；仅原向量从HBF读取。GPU中有足够暂存空间用于同batch复用，batch内每页只读取一次。跨batch不保留原向量，故主表是冷batch场景。',
 '- 页边界按真实字节区间求并集；独立dense bitmap复核全部127个batch的页数和bank工作量。两条查询在B64与其他B的路由集合存在差别，按各B实际GPU路由分别统计；不强行假设所有内部候选相同。先前各B最终top10均一致。',
 '- GPU侧工作G=GEMM+cuVS top-k+最终合并，不包括路由/分组、输入输出。它是实测GPU检索阶段时间，不能称作纯ALU计算时间。',
 '', '## 页数与带宽门槛','',
 'N(B)为batch内不同4KiB页数；D(B)=4096N(B)。若有效冷页服务带宽为W GB/s，则均匀流式近似Tread(ms)=D/(W×10^6)。切换门槛W*=D/(G×10^6)。W低于门槛时读取服务更慢，高于门槛时GPU阶段更慢；此判定以GPU成本不因接收/并发而改变为条件。',
 '', '|B|平均不同list|平均不同4KiB页|冷读GB|GPU G ms|W* GB/s|384GB/s读取ms|条件主导阶段|','|---:|---:|---:|---:|---:|---:|---:|---|']
for r in s:
 t=r['effective_bandwidth_service_ms']['384'];g=r['gpu_score_select_ms'];label='HBF读取' if t>g else 'GPU侧'
 if abs(t-g)/max(t,g)<.1:label+='（临界）'
 lines.append(f"|{r['batch']}|{r['unique_lists']:.2f}|{r['unique_pages']:.2f}|{r['page_bytes']/1e9:.3f}|{g:.3f}|{r['break_even_effective_GBs']:.1f}|{t:.3f}|{label}|")
lines+=['', '合并后，B64已经覆盖约90%的原向量字节；B512起接近全库，B2048及4096覆盖整个8GB。IO需求趋于饱和，而距离计算/选择工作继续增长，这是此负载随batch切换的原因。它不是一般ANNS都成立的定律。',
 '', '## 不合并读取会改变结论','', '|B|逐query冷页请求数之和|逐query冷读GB|批内合并减少倍数|不合并时W* GB/s|','|---:|---:|---:|---:|---:|']
for r in s:lines.append(f"|{r['batch']}|{r['independent_query_pages']:.2f}|{r['independent_query_page_bytes']/1e9:.3f}|{r['batch_coalescing_factor']:.2f}|{r['independent_break_even_GBs']:.1f}|")
lines+=['', '逐query列是在每个query内部去重，但跨query既不缓存也不合并的请求策略模型；不是实测cuVS HBF流量。实际bank buffer/GPU缓存/在途合并可减少物理sense，不能直接把请求数当作实际sense。合并场景冷页只sense一次的前提是读取后留到该batch所有消费者完成，避免再次取回。',
 '', '## sense、bank与接口带宽必须一起约束','',
 '一般资源下界：T_HBF >= max(max_b N_b*tR, max_c D_c/W_c, command_issue_demand/issue_rate, receiver_demand/receiver_rate)。这些资源可能重叠，不能把它们的下界简单相加，也不能把最大下界当成已经实测/保证的完成延迟。',
 '为与既有模拟一致，单列旧描述性配置：256 banks、16 channels、tR=2.72us、每channel24GB/s、page_id%256条带映射。沿用参数不代表物理HBF校准。其总sense供给上限约385.5GB/s，链路384GB/s；本轮连续list页分布十分均衡。',
 '', '|B|最大bank页数均值|sense资源下界ms|channel资源下界ms|256banks下允许的tR门槛us|','|---:|---:|---:|---:|---:|']
for r in s:lines.append(f"|{r['batch']}|{r['max_bank_pages']:.2f}|{r['legacy_bank_floor_ms']:.3f}|{r['legacy_link_floor_ms']:.3f}|{r['sustainable_sense_us_threshold_256banks']:.3f}|")
lines+=['', '本轮未运行有限队列event simulator，也未测receiver、命令处理或HBF→GPU接收干扰。384GB/s场景相当于假设这些环节能提供接近该带宽；实际达不到时应沿W*表向IO受限方向重新判断。',
 'OCP v0.7.0 Table2列出3072GB/s接口有效上限，Table4另列0.384/1.536/3.072TB/s speed grades；这些不能直接当作当前冷页供给实测。更不能把旧模型的256banks、2.72us与3.072TB/s拼成一个可实现设备：该bank配置自身只供给约0.386TB/s。3.072TB/s若真可持续提供冷页，本批数据只需约2.35–2.60ms，所有B均由当前GPU路径主导。',
 '来源：[OCP HBF v0.7.0，§4.1–4.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。文档Features处出现TiB/s措辞，本文按Table2的GB/s计算，避免混用二进制/十进制单位。',
 '', '## 延迟与稳态吞吐不能混为一谈','',
 '现有检索函数在全部输入可用后启动GEMM，未实现HBF流式接收。因此直接移植的冷batch是取数再计算，条件串行估计应使用T_GPU_endpoint + Tread + 未计入的接收/控制成本；不是max(T_GPU,Tread)。例如384GB/s下B2048约47.63+20.83=68.46ms，B4096约87.22+20.83=108.05ms，仍未计接收开销。',
 '只有实现跨list或跨batch流水线并有足够buffer/并发，稳态资源主导项才可能接近max；其重叠收益尚未实测。HBF写入GPU内存还可能和GEMM读写争用带宽，不能默认GPU时间完全不变。',
 '', '## 跨batch缓存：当前数据规模的关键限制','',
 '完整原向量库只有8GB，小于当前32GiB预算。若保留原向量缓存，处理完整4096查询池总共只需读1,953,125个不同页（8GB），以后重复相同查询池可无原向量HBF读取。每个B的cache-cold第一遍新增页明细在results.json中；不能把冷batch读取模型误作该小数据集的长期稳态瓶颈。',
 '要验证持续HBF/GPU瓶颈切换，需要明确限制原向量缓存、或使用超过GPU缓存容量的数据/工作集，并测有效冷页供给、接收和计算的重叠。最小可证伪门槛：本负载合并读取的B2048若有效冷页供给低于183GB/s，读取阶段就长于当前43.70ms评分+选择；若高于该值而仍主要等IO，应检查bank偏斜、命令发射或接收干扰。',
 '', '工件：results.json/summary.csv保存所有页、bank、阈值和独立query策略；routes_B*.npy为路由；independent_page_audit.json为独立页计数核验；bottleneck.png/.svg为条件瓶颈图。']
(P/'README.md').write_text('\n'.join(lines)+'\n');print('AUDIT_AND_REPORT_COMPLETE',checked)
