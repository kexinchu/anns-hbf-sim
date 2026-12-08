from pathlib import Path
import json
P=Path(__file__).resolve().parent
s=json.loads((P/'summary.json').read_text())['summary'][0]
F=475681488800
T=s['wall_ms'];G=s['stages_ms']['gemm'];S=s['stages_ms']['local_top10'];O=T-G-S
metrics=dict(useful_flops=F,endpoint_ms=T,gemm_ms=G,topk_ms=S,other_ms=O,
             effective_TF=F/T/1e9,gemm_useful_TF=F/G/1e9,
             target38_endpoint_ms=F/38/1e9,
             model_perfect_useful_gemm38_ms=F/38/1e9+T-G,
             model_perfect_useful_gemm38_TF=F/(F/38/1e9+T-G)/1e9,
             model_zero_gemm_TF=F/(T-G)/1e9,
             model_zero_topk_TF=F/(T-S)/1e9)
(P/'best_budget.json').write_text(json.dumps(metrics,indent=2))
stages=list(s['stages_ms'].items());stages.append(('host / event gaps (residual)', T-sum(x[1] for x in stages)))
labels=['输入传输','粗路由','分组 / 打包准备','距离 GEMM','局部精确 top-k','全局合并','结果传回','端点残差']
colors=['#547c8a','#547c8a','#529e8a','#2c8cba','#7c62b1','#a07b54','#547c8a','#9da9b1']
bars=[];table=[]
for ((key,v),label,col) in zip(stages,labels,colors):
 bars.append(f'<div style="display:flex;align-items:center;margin:7px 0"><span style="width:160px">{label}</span><div style="height:25px;background:{col};width:{v/T*650:.2f}px"></div><span style="padding-left:8px">{v:.3f} ms · {v/T*100:.1f}%</span></div>')
 table.append(f'|{label}|{v:.3f}|{v/T*100:.1f}%|')
panel=f'''<section><h2>最快已验证组合：端到端吞吐预算</h2>
<p>同索引 / 同候选 / 同召回，B=2048。正式 12 轮均值：<b>{T:.3f} ms，{F/T/1e9:.3f} TFLOP/s</b>。分子仅计有效候选距离的 {F/1e9:.3f} GFLOP；分母包括完整检索。单位为 TFLOP/s。</p>
<h3>阶段成本分布（12 轮均值，非真实时间线）</h3>{''.join(bars)}
<p>GEMM 有效吞吐为 <b>{F/G/1e9:.3f} TFLOP/s</b>；非 GEMM 阶段合计 <b>{T-G:.3f} ms</b>。GEMM 占端点 {G/T*100:.1f}%，选择占 {S/T*100:.1f}%。下方真实 trace 保留原始间隙，均值条形图不伪装成调用栈。</p>
<h3>为什么 38 TFLOP/s 不是只优化 GEMM 就能达到？</h3>
<p>38 TFLOP/s 要求整个端点 ≤ <b>{F/38/1e9:.3f} ms</b>，而当前非 GEMM 部分已需 {T-G:.3f} ms。即使 GEMM 零耗时，保持其他阶段不变也只有 {F/(T-G)/1e9:.2f} TFLOP/s。</p>
<p>更合理的乐观模型：GEMM 的<b>有效</b>计算达到 38 TFLOP/s，其他成本不变 → {metrics['model_perfect_useful_gemm38_ms']:.3f} ms / <b>{metrics['model_perfect_useful_gemm38_TF']:.2f} TFLOP/s</b>。这是假设推演，不是测量。</p>
<label>假设 GEMM 有效吞吐 <input id="gtf" type="range" min="10" max="38" step="0.1" value="{F/G/1e9:.1f}"> <span id="gv"></span></label><br>
<label>top-k 加速倍数 <input id="ss" type="range" min="1" max="10" step="0.1" value="1"> <span id="sv"></span></label><br>
<label>其余成本保留比例 <input id="oo" type="range" min="0" max="1" step="0.01" value="1"> <span id="ov"></span></label>
<p id="model" style="font-size:22px"></p>
<p class="muted">模型保持工作量不变，假设各阶段串行且互不影响。没有计入实现融合可能带来的寄存器压力或额外访存，不能作为性能承诺。</p>
<h3>硬件证据与下一步判别</h3>
<p>现有同路径计数器：GEMM 读 10.75 GB、写 4.92 GB；选择读 4.84 GB、写 86.30 MB。去除分数物化需要重新设计精确选择与 GEMM 的结合，同时验证是否损害 GEMM occupancy。内存流量不是耗时中可简单相加的一项。</p>
<table><tr><th>本轮新采集的计数器</th><th>GEMM</th><th>精确 top-k</th></tr><tr><td>Registers / thread</td><td>128</td><td>47</td></tr><tr><td>Achieved occupancy</td><td>33.24%</td><td>79.61%</td></tr><tr><td>Issue slots busy</td><td>74.09%</td><td>57.93%</td></tr><tr><td>No eligible warp</td><td>25.89%</td><td>42.06%</td></tr><tr><td>DRAM throughput / sustained peak</td><td>54.95%</td><td>64.19%</td></tr><tr><td>主要算术管线</td><td>FMA 约 53.3%（含整数乘加，不能直接等同 FP32 峰值利用率）</td><td>ALU 约 64.8%</td></tr></table>
<p>GEMM 的 occupancy 明确受寄存器限制；但提高 occupancy 不保证加速，必须避免 spill 或降低 tile 复用。top-k 已有较高 occupancy，仍有显著数据依赖等待，不能只靠增加 warp。Warp stall 指标不是可相加的端到端阶段耗时。</p>
<p>新计数器见 best_diagnosis-details.txt。NCU replay 的 SM 时钟为 1.41 GHz，GEMM 约 39.22 ms；不能与标称 boost 峰值或无 profiler 的 34.25 ms 混算。页面的正式延迟始终使用无 profiler 的 12 轮均值。</p>
</section>'''
base=(P/'profile_flamechart.html').read_text()
base=base.replace('<title>cuVS IVF-Flat vs grouped GEMM — A6000 profile</title>', '<title>Best IVF-Flat path — bottleneck explorer</title>')
base=base.replace('<h1>A6000 · B=2048 · IVF-Flat 检索时间线</h1>', '<h1>最快组合 · A6000 · B=2048 · 瓶颈分析</h1>'+panel)
base=base.replace("e.pid===2&&e.name.endsWith('_'+run)", "e.pid===2&&e.name.startsWith('composed')&&e.name.endsWith('_'+run)")
extra=f'''<script>function budget(){{let g=+document.getElementById('gtf').value,s=+document.getElementById('ss').value,o=+document.getElementById('oo').value;document.getElementById('gv').textContent=g.toFixed(1)+' TFLOP/s';document.getElementById('sv').textContent=s.toFixed(1)+'x';document.getElementById('ov').textContent=(100*o).toFixed(0)+'%';let t={F/1e9}/g+{S}/s+{O}*o;document.getElementById('model').textContent='假设推演：'+t.toFixed(2)+' ms → '+({F/1e9}/t).toFixed(2)+' TFLOP/s';}}for(let id of ['gtf','ss','oo'])document.getElementById(id).oninput=budget;budget();</script>'''
(P/'best_bottleneck.html').write_text(base.replace('</html>',extra+'</html>'))
report=f'''# 最快 IVF-Flat 组合：端到端吞吐预算

固定 B=2048；CUTLASS grouped FP32 GEMM + cuVS distributed whole-list exact top10。
数据来自本目录 summary.json 的 12 轮无 profiler 配对测量；图中真实时间线来自 full_vs_composed.trace.json。新硬件计数器另见 best_diagnosis-details.txt。

|阶段|毫秒|端点占比|
|---|---:|---:|
{chr(10).join(table)}

有效 FLOPs={F:,}；端点 {T:.6f} ms；端点有效吞吐 {F/T/1e9:.4f} TFLOP/s。
GEMM 有效吞吐 {F/G/1e9:.4f} TFLOP/s；非 GEMM 时间 {T-G:.6f} ms。

以下是串行、其他成本不变的假设模型，不是实测：
- 38 TFLOP/s 端点目标：{F/38/1e9:.4f} ms。
- GEMM 有效吞吐达到 38 TFLOP/s：端点 {metrics['model_perfect_useful_gemm38_ms']:.4f} ms，{metrics['model_perfect_useful_gemm38_TF']:.4f} TFLOP/s。
- GEMM 零成本：{metrics['model_zero_gemm_TF']:.4f} TFLOP/s。
- 局部 top-k 零成本：{metrics['model_zero_topk_TF']:.4f} TFLOP/s。

38.7 TFLOP/s 是 A6000 标称 FP32 算术峰值，不是 ANN endpoint 吞吐保证。有效 FLOPs 排除 padding、选择、地址计算等工作。保持 FP32 计算约束，不能以 TF32 / BF16 Tensor Core 峰值替换该上限。

优先问题：GEMM 的 tile 浪费和非 FMA 指令/依赖；寄存器限制下的可驻留 warp 数；精确 top-k 的扫描、同步与分数矩阵读写。需要以完整端点检验，不能把 warp stall 百分比直接画成独立可消除的毫秒数。
'''
(P/'BEST_BOTTLENECK.md').write_text(report)
with (P/'BEST_BOTTLENECK.md').open('a') as f:
 f.write('''
## 本轮新增 NCU 实测

|计数器|GEMM|cuVS top-k|
|---|---:|---:|
|每线程寄存器|128|47|
|Achieved occupancy|33.24%|79.61%|
|Issue slots busy|74.09%|57.93%|
|No eligible warp|25.89%|42.06%|
|DRAM throughput|54.95%|64.19%|

GEMM 寄存器限制使最多驻留 4 CTA/SM；FMA 管线活跃约 53.3%，该指标包含整数乘加，不直接等于 FP32 峰值百分比。top-k ALU 约 64.8%，存在明显 L1TEX scoreboard 数据依赖等待；高 occupancy 不等于每周期都有可发射 warp。

NCU replay 固定/采样 SM 时钟约 1.41 GHz，GEMM 39.22 ms，top-k 10.54 ms；只用于诊断，不替代无 profiler 的阶段延迟。不能把 profiler 自动生成的 estimated speedup 当作可兑现的端到端收益。
''')
print(json.dumps(metrics,indent=2))
