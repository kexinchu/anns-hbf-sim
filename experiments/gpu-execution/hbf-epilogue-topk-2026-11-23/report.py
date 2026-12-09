from pathlib import Path
import json,csv,hashlib,re
from html import escape
P=Path(__file__).resolve().parent;d=json.loads((P/'summary.json').read_text());s=d['summary'];choice=d['chosen']
metrics={}
keys=['launch__registers_per_thread','sm__warps_active.avg.pct_of_peak_sustained_active','dram__bytes_read.sum','dram__bytes_write.sum','gpu__time_duration.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']
for name in ['baseline','fused']:
 rows=list(csv.DictReader((P/(name+'_raw.csv')).open()));units=next((r for r in rows if not r.get('ID')),{});out=[]
 for r in rows:
  if not r.get('ID'):continue
  m=dict(kernel=r['Kernel Name'])
  for k in keys:
   if r.get(k):m[k]=dict(value=float(r[k].replace(',','')),unit=units.get(k,''))
  out.append(m)
 metrics[name]=out
(P/'metrics.json').write_text(json.dumps(metrics,indent=2));print('METRICS',json.dumps(metrics,indent=2))
def traffic(name):
 scale={'byte':1,'Kbyte':1e3,'Mbyte':1e6,'Gbyte':1e9}
 return {k:sum(r[k]['value']*scale.get(r[k]['unit'],1) for r in metrics[name] if k in r) for k in ['dram__bytes_read.sum','dram__bytes_write.sum']}
tr={n:traffic(n) for n in metrics};(P/'traffic.json').write_text(json.dumps(tr,indent=2))
lines=[]
for name,r in s.items():
 t=r['stages_ms'];lines.append(f'|{name}|{r["wall_ms"]:.3f}|{t["gemm"]:.3f}|{t.get("local_top10",0):.3f}|{t["global_merge"]:.3f}|{r["effective_TF"]:.3f}|')
report=f'''# GEMM epilogue 内精确局部 top-k：A6000 实测

本轮最佳融合为 `{choice}`；端点 {s[choice]['wall_ms']:.3f} ms，冻结强串行基线 {s['baseline']['wall_ms']:.3f} ms。未胜过基线，保留原串行实现。

## 实验约束

2026-11-23，全部编译、GPU 实验、分析和绘图在 cloudsys02 物理 GPU 0 RTX A6000 上完成。开始时原 GPU 1 有其他任务，未中断它。基线和所有候选均在 GPU 0 重测，不与之前 GPU 1 的绝对时间相减。

同一 Text2Image10M，D200，IVF4096，nprobe256，B2048，FP32 SIMT，TF32 关闭，k10；同索引成员、向量、候选和独立测试查询。32 GiB 内存预算，CuPy pool 上限30 GiB。端点 CPU query 输入到 CPU top10 输出，包括路由、分组/pack、内存分配、距离计算、选择及合并。索引构建、embedding、排队、HBF读取不在端点中。

冻结基线直接加载 libcache.so 的64×128 CTA/32×64 warp tile、carveout50，与官方cuVS distributed整list选择器组合。融合保留同一CUTLASS Mma主循环与累加映射，将每16行共享内存输出stripe内的选择替换为官方Faiss WarpSelect、cuVS distributed、cuVS immediate三种实现。最终仅输出每128候选的局部top10分数和ID，不物化完整分数矩阵。

分块top-k精确性：任一全局top-k元素必在其所属分块top-k内（并列分数按允许的top-k语义处理）。本数据最终逐query top10集合完全相同。边界检查另外验证短于k、N=127/128/129/257与M跨64边界的局部值和ID；直接与原GEMM生成的FP32分数逐值比较，避免CPU/GPU点积舍入差异。

## 正式结果

调参每候选预热2次、计时4次，按端点选择融合实现，再冻结做12轮交替顺序配对。性能统计针对固定测试batch重复运行，不代表跨数据集或未见shape泛化。

|路径|完整端点 ms|GEMM或融合 ms|独立局部选择 ms|最终合并 ms|有效TFLOP/s|
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

`split128` 用原GEMM写出分数，再用官方选择器按128候选分块选择，隔离细粒度选择与合并的成本。
融合相对冻结基线的配对节省为 {d['paired']['baseline']['saved_ms']:.3f} ms，近似95% t区间 {d['paired']['baseline']['approx95_t_interval']}；相对split128节省 {d['paired']['split128']['saved_ms']:.3f} ms。负值表示变慢。

**融合kernel包含距离和选择，不将其全部耗时称作纯GEMM变慢。** 重编译但仍物化分数的独立8轮控制：{json.dumps(d['recompile_control'],ensure_ascii=False)}。不同配对组不混算收益。

## 数据传递与新增工作

完整分数缓冲：{s['baseline']['score_bytes']/1e9:.3f} GB → {s[choice]['score_bytes']/1e9:.3f} GB。
局部top10中间输出（分数+ID）：{s['baseline']['local_top10_bytes']/1e9:.3f} GB → {s[choice]['local_top10_bytes']/1e9:.3f} GB。
函数内报告live GPU内存：{s['baseline']['gpu_live_bytes']/1e9:.3f} GB → {s[choice]['gpu_live_bytes']/1e9:.3f} GB。live不是驱动级峰值，pool保留不等于有效workspace。

NCU对距离/选择/两次合并这些核心kernel采集的实际DRAM流量（不含路由与pack）：

|路径|读取GB|写入GB|
|---|---:|---:|
|baseline|{tr['baseline']['dram__bytes_read.sum']/1e9:.3f}|{tr['baseline']['dram__bytes_write.sum']/1e9:.3f}|
|fused|{tr['fused']['dram__bytes_read.sum']/1e9:.3f}|{tr['fused']['dram__bytes_write.sum']/1e9:.3f}|

流量变化不等于端点收益：更细粒度的精确选择需要反复维护局部队列，并产生更多待合并候选。输出分数矩阵虽消失，新的候选与合并工作仍须计入。

## 寄存器与证据边界

build_*.log保存每种融合核寄存器与静态spill；metrics.json和baseline/fused_details.txt保存实际occupancy与流量。NCU replay时钟、耗时只作诊断，不替换正式无profiler结果。若融合与基线occupancy相同，则不能将全部负收益归因于occupancy下降；若出现少量spill，也不能据此将全部新增时间归因于spill。

最初真实查询检查通过，但短于k的tile测试暴露官方unsigned队列适配问题：dummy key不能直接当浮点分数，空队列初始索引也不能当有效ID。最终使用k=min(10,len)只输出有效候选，其余槽显式补(-inf,-1)，并保留dummy浮点转换。tile_checks.json是最终通过证据；pre_tail_fix与tile_checks_fixed.log保留失败记录，修复前计时不作为最终结论。一次尝试访问队列内部状态的方案编译失败，最终实现仅调用官方公开方法。非有限输入及固定ID tie-break不属于本轮新增保证。

## 查看与复现

- fusion_flamechart.html / fusion_overview.svg：完整端点GPU时间线，融合核单独标色；不是CPU调用栈采样。
- fusion.nsys-rep / fusion.sqlite / trace.json：原始时间线与Perfetto导出。
- baseline.ncu-rep / fused.ncu-rep：寄存器、occupancy、DRAM、FFMA计数器。
- results.json / tuning.json / recompile_control.json / tile_checks.json：计时、控制和正确性证据。
- build.py / fused.cu / bench_fusion.py / source_hashes.txt：实现与来源。

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-epilogue-topk-2026-11-23/bench_fusion.py
```
'''
(P/'README.md').write_text(report)
gm={n:next(r for r in metrics[n] if 'cutlass_grouped' in r['kernel']) for n in metrics}
reg='launch__registers_per_thread';occ='sm__warps_active.avg.pct_of_peak_sustained_active';ffma='smsp__sass_thread_inst_executed_op_ffma_pred_on.sum'
resource=f'''\n## 本轮主核计数器结论

|指标|基线 GEMM|融合距离+选择|
|---|---:|---:|
|每线程寄存器|{gm['baseline'][reg]['value']:.0f}|{gm['fused'][reg]['value']:.0f}|
|Achieved occupancy|{gm['baseline'][occ]['value']:.2f}%|{gm['fused'][occ]['value']:.2f}%|
|实际 FFMA thread 指令数|{gm['baseline'][ffma]['value']:.0f}|{gm['fused'][ffma]['value']:.0f}|

这次没有证据表明 occupancy 下降是主要原因：两者约33%，实际距离 FFMA 工作量相同。最佳融合核编译报告为8 bytes spill stores与8 bytes spill loads（静态报告，不是实际总流量）。融合包含更多队列操作，同时局部候选放大导致最终合并增加；不能将融合核全部新增时间称作纯GEMM算术变慢。
'''
with (P/'README.md').open('a') as f:f.write(resource)
page=(P/'fusion_flamechart.html').read_text()
panel=f'''<section><h2>实际访存与寄存器</h2><table><tr><th>指标</th><th>强串行基线</th><th>融合</th></tr><tr><td>核心 kernel DRAM 读取</td><td>{tr['baseline']['dram__bytes_read.sum']/1e9:.2f} GB</td><td>{tr['fused']['dram__bytes_read.sum']/1e9:.2f} GB</td></tr><tr><td>核心 kernel DRAM 写入</td><td>{tr['baseline']['dram__bytes_write.sum']/1e9:.2f} GB</td><td>{tr['fused']['dram__bytes_write.sum']/1e9:.2f} GB</td></tr><tr><td>主核每线程寄存器</td><td>{gm['baseline'][reg]['value']:.0f}</td><td>{gm['fused'][reg]['value']:.0f}</td></tr><tr><td>主核 occupancy</td><td>{gm['baseline'][occ]['value']:.2f}%</td><td>{gm['fused'][occ]['value']:.2f}%</td></tr></table><p>核心流量包括距离、选择、最终合并，不包括路由与pack。真实距离 FFMA 工作量相同。融合有少量静态spill，但occupancy没有下降，不能把全部负收益归因于寄存器压力。</p></section>'''
page=page.replace('<div id="summary"></div>','<div id="summary"></div>'+panel)
(P/'fusion_flamechart.html').write_text(page)
events=json.loads((P/'trace.json').read_text())['traceEvents'];names=['baseline',choice];eps=[next(e for e in events if e['name']==n+'_B2048_1') for n in names];mx=max(e['dur'] for e in eps)
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="410"><rect width="1200" height="410" fill="#f5f8fb"/><g font-family="Arial,sans-serif" fill="#1c3548"><text x="30" y="35" font-size="24">Exact top-k epilogue fusion: A6000 / B=2048</text><text x="30" y="65" font-size="14">Real second Nsight capture; common scale. Orange = distance + selection, red = final merge.</text>']
colors={'GEMM':'#2c8cba','Fused':'#d77d32','top-k':'#7c62b1','Merge':'#b55172','other':'#529e8a'}
for i,ep in enumerate(eps):
 y=110+i*120;out.append(f'<text x="30" y="{y}" font-size="19">{ep["name"]}: {ep["dur"]/1000:.3f} ms NVTX endpoint</text>')
 for k in events:
  if k['pid']!=1 or k['args']['endpoint']!=ep['name']:continue
  x=30+(k['ts']-ep['ts'])/mx*1130;w=k['dur']/mx*1130;kind=k['args']['kind'];out.append(f'<rect x="{x}" y="{y+18}" width="{w}" height="35" fill="{colors[kind]}"><title>{escape(k["name"])} {k["dur"]/1000:.6f} ms</title></rect>')
  if w>100:out.append(f'<text x="{x+4}" y="{y+41}" font-size="14" fill="white">{kind}: {k["dur"]/1000:.2f} ms</text>')
out.append(f'<text x="30" y="350" font-size="17">Unprofiled paired endpoint: baseline {s["baseline"]["wall_ms"]:.2f} ms; fused {s[choice]["wall_ms"]:.2f} ms.</text><text x="30" y="380" font-size="15">Eliminating the score matrix adds per-tile selection and more candidates to merge.</text></g></svg>')
(P/'fusion_overview.svg').write_text(''.join(out))
paths=list(P.glob('*.py'))+list(P.glob('*.cu'))+list(P.glob('*.so'))+[Path('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so'),Path('/home/kec23008/hbf-official-topk-2026-11-20/libdirect.so')]
(P/'source_hashes.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p) for p in paths))
print('REPORT_READY')
