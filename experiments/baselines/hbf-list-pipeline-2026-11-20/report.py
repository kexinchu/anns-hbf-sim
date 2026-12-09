from pathlib import Path
import json,statistics,hashlib,re,shutil,subprocess
from html import escape
P=Path(__file__).resolve().parent
d=json.loads((P/'summary.json').read_text());s=d['summary'];prof=json.loads((P/'profile_summary.json').read_text());freeze=json.loads((P/'freeze.json').read_text())
fmt=lambda x:f'{x:.3f}'
lines=[]
for n,r in s.items():lines.append(f'|{n}|{r["wall_ms"]:.3f}|{r["effective_TF"]:.3f}|{r["score_bytes"]/1e9:.3f}|{r["gpu_live_bytes"]/1e9:.3f}|')
pa={}
for n in ['serial','overlap','priority_serial','overlap_high']:
 rr=[r for r in prof if r['name'].startswith(n+'_B2048_')]
 pa[n]={k:statistics.mean(r[k] for r in rr) for k in ['gemm_ms','topk_ms','actual_kernel_overlap_ms']}
gdelta=pa['overlap_high']['gemm_ms']-pa['priority_serial']['gemm_ms'];sdelta=pa['overlap_high']['topk_ms']-pa['priority_serial']['topk_ms'];ov=pa['overlap_high']['actual_kernel_overlap_ms']
report=f'''# 保留强 GEMM 的按 list 双缓冲流水：A6000 配对结果

**不替换完整串行基线。** 默认优先级几乎没有真实 kernel 重叠；高优先级选择器可重叠约 {ov:.3f} ms，但 GEMM 累计变慢约 {gdelta:.3f} ms，抵消大部分收益。高优先级四组流水节省内存，未获得端到端净加速。

## 冻结条件

所有 GPU 实验、统计、图生成在 cloudsys02 物理 GPU 1 RTX A6000 上完成。B=2048，Text2Image10M，D=200，IVF4096，nprobe256，k10，FP32 SIMT，TF32 关闭。同一索引/候选/查询/ground truth，CPU query 输入到 CPU top10 输出；包括路由、分组、query pack、动态分组规划、元数据传输、分配、GEMM、选择和合并。不含编码、建索引、batch 等待或 HBF 读取。

先对 original / cache100 / cache50 的 GEMM 配置做 8 轮正反序配对，均搭配同一官方 cuVS distributed whole-list top10，冻结 cache50。GEMM 仍为 64×128 CTA / 32×64 warp tile；直接加载原 libcache.so 与 libdirect.so，未重编译或修改 CUDA kernel。固定 32 GiB 预算，CuPy pool 上限 30 GiB；同组分组串行与流水使用完全相同的两个缓冲及元数据。

## 实现

按本批 query-list score 数动态划分连续 list 区间，整个 list 不拆开，保留 list 内跨 query 向量复用。规划读取 4097 项 prefix 元数据并构造各组 task/score prefix，其成本包含在 group_pack_prepare。两个 score buffer 轮转：producer 等待对应 buffer 的上一轮消费完成；consumer 等待本组 GEMM 完成；最终 merge 等待所有选择结束。各组仍写入原 query-list top10 输出位置。

基线使用完整分数矩阵。分组串行与双 stream 流水共享相同组边界、内核与双缓冲，仅调度依赖不同。分别测试 2/4/8/16/32 组；默认流水冻结 2 组，高优先级流水冻结 4 组。两次独立实验各做 12 轮正反顺序配对，不能跨实验组相减作为收益。调参只用时间，不用召回标签；结论仅针对这批固定独立测试查询，未证明新 shape 泛化。

## 无 profiler 正式结果

|路径|端点 ms|有效 TFLOP/s|score buffer GB|函数内 live GPU GB|
|---|---:|---:|---:|---:|
{chr(10).join(lines)}

全部正式运行 recall@10=0.993798828125，逐 query top10 集合与参考完全一致。live 是函数内报告值，不是驱动级 high-water；pool 保留内存不等于有效 workspace。默认 2 组因边界向整 list 取整，两个等大 buffer 总量略大于完整分数矩阵，但两者仍满足相同预算。

默认流水比其完整串行慢 1.728 ms，配对节省量的近似 95% t 区间 [-2.074,-1.382] ms；比两组串行慢 0.680 ms。
高优先级流水比其完整串行慢 1.366 ms，配对节省量区间 [-1.739,-0.993] ms；比四组串行慢 0.154 ms，区间 [-0.482,+0.174] ms，不能宣称净收益。

## 真实重叠与争用

独立 Nsight Systems 的两次捕获平均值（不是无 profiler 端点）：

|路径|GEMM kernel 累计 ms|top-k kernel 累计 ms|真实 kernel 交集 ms|
|---|---:|---:|---:|
'''
for n,v in pa.items():report+=f'|{n}|{v["gemm_ms"]:.3f}|{v["topk_ms"]:.3f}|{v["actual_kernel_overlap_ms"]:.3f}|\n'
report+=f'''
高优先级相对同四组串行：重叠 {ov:.3f} ms；GEMM 累计延长 {gdelta:.3f} ms；top-k 累计延长 {sdelta:.3f} ms。因此仅从这两个 kernel 家族的区间并集看，净减少约 {ov-gdelta-sdelta:.3f} ms。这不是端点节省，还需算组间间隙、准备、调度及其他阶段，正式端点没有净收益。

**不能将 CUDA event 重叠当成真实计算重叠。** 默认流水事件交集约 16.60 ms、选择 event 累计约 27.12 ms，但 GPU kernel 真正重叠只有约 0.06 ms，选择 kernel 实际累计约 10.59 ms。事件间包含排队等待。高优先级调度改变了执行顺序，实际重叠显著增加，但 GEMM 也变慢；这是资源争用的直接对照证据，尚未进一步拆分 SM、寄存器、缓存与带宽各自的贡献。

## 结论与后续边界

冻结采用完整串行 cache50 + 官方整 list 选择器。当前实验否定“原 GEMM 不受影响就能免费隐藏 top-k”的假设，不否定所有融合/流水方式。后续若继续，应减少分数物化或明确划分计算资源，而不是继续只增加 stream/组数。四组双缓冲把分数缓冲减半、live GPU 减少约 2.38 GB，是独立于延迟的内存收益。

## 工件和复现

- pipeline_flamechart.html：真正按 CUDA stream 分轨的交互火焰时间线，点击 kernel 查看 launch 配置。
- pipeline.nsys-rep / pipeline.sqlite / trace.json：原始 profiler / SQL / Perfetto 时间线。
- freeze.json / tuning.json / priority_tuning.json：冻结与调参原始记录。
- results.json / priority_results.json / summary.json：正式配对结果。
- generated_pipeline.py：完整生成后的执行代码。
- accepted.py：继续采用的完整串行入口。

首次 profile.py 与依赖 experiment 模块重名导致导入失败，保留 profile.log；之后修正独立命名空间。initial_validation_in_range.nsys-rep 的 NVTX 范围包含验证开销，不用于最终端点时间线。最终 pipeline.nsys-rep 已将验证移出范围；范围仍略宽于内部 wall 计时（末尾工作量统计），图中明确是 profiler NVTX 范围，不替代正式计时。没有 CPU sampled stacks，图为 GPU flame timeline。

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-list-pipeline-2026-11-20/accepted.py
```
'''
(P/'README.md').write_text(report)
(P/'accepted.py').write_text("import runpy\nglobals().update(runpy.run_path('/home/kec23008/hbf-list-pipeline-2026-11-20/experiment.py',run_name='pipeline_driver'))\nconfigure('cache50')\nans,r=one('monolithic');print(json.dumps(r,indent=2))\n")
html=(P/'pipeline_flamechart.html').read_text()
banner=f'<p style="padding:16px;background:#fff0da"><b>结论：保留完整串行。</b>高优先级四组流水实际重叠 {ov:.2f} ms，但 GEMM 累计延长 {gdelta:.2f} ms；正式端点相对同批完整串行慢 1.37 ms。分数缓冲从 4.76 GB 降到 2.38 GB。priority_* 为第二组配对基线，不与第一组跨组相减。</p>'
html=html.replace('<div id="summary">',banner+'<div id="summary">')
(P/'pipeline_flamechart.html').write_text(html)
# Static preview uses measured second capture, common scale, separate compute/select lanes.
events=json.loads((P/'trace.json').read_text())['traceEvents']
names=['monolithic','priority_serial','overlap_high']
eps=[next(e for e in events if e['name']==n+'_B2048_1') for n in names];mx=max(e['dur'] for e in eps)
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="540"><rect width="1200" height="540" fill="#f5f8fb"/><g font-family="Arial,sans-serif" fill="#1c3548"><text x="30" y="34" font-size="23">A6000 B=2048: real overlap versus GEMM slowdown</text><text x="30" y="61" font-size="14">Measured second Nsight capture. Common scale; blue GEMM, purple exact top-k. Not CPU stack samples.</text>']
for i,ep in enumerate(eps):
 y=100+i*130
 out.append(f'<text x="30" y="{y}" font-size="18">{ep["name"]}: {ep["dur"]/1000:.3f} ms NVTX endpoint</text>')
 for kind,offset,col in [('GEMM',12,'#2c8cba'),('top-k',47,'#7c62b1')]:
  out.append(f'<text x="30" y="{y+offset+20}" font-size="14">{kind}</text>')
  for k in events:
   if k['pid']!=1 or k['args']['endpoint']!=ep['name'] or k['args']['kind']!=kind:continue
   x=100+(k['ts']-ep['ts'])/mx*1060;w=k['dur']/mx*1060
   out.append(f'<rect x="{x}" y="{y+offset}" width="{w}" height="29" fill="{col}"><title>{escape(k["name"])} {k["dur"]/1000:.6f} ms</title></rect>')
   if w>75:out.append(f'<text x="{x+4}" y="{y+offset+20}" font-size="13" fill="white">{k["dur"]/1000:.2f} ms</text>')
out.append(f'<text x="30" y="503" font-size="16">Two-capture mean: overlap {ov:.2f} ms; extra GEMM {gdelta:.2f} ms; extra top-k {sdelta:.2f} ms.</text></g></svg>')
(P/'pipeline_overview.svg').write_text(''.join(out))
node=shutil.which('node')
if node:
 js='\n'.join(re.findall(r'<script>(.*?)</script>',html,re.S));(P/'page_script.js').write_text(js)
 check=subprocess.run([node,'--check',str(P/'page_script.js')],capture_output=True,text=True)
 (P/'page_syntax_check.txt').write_text(str(check.returncode)+'\n'+check.stdout+check.stderr);assert check.returncode==0
paths=list(P.glob('*.py'))+[Path('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so'),Path('/home/kec23008/hbf-official-topk-2026-11-20/libdirect.so')]
(P/'final_hashes.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p) for p in paths))
print('REPORT_READY',pa)
