import json, pathlib, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(pathlib.Path('result.json').read_text())
names=['fp32','bf16','fp8']; summaries={}
for name in names:
    rows=[v for v in r['rows'] if v['format']==name]
    ms=statistics.mean(v['mean_ms'] for v in rows)
    size={'fp32':4,'bf16':2,'fp8':1}[name]
    summaries[name]={'ms':ms,'min_ms':min(v['mean_ms'] for v in rows),'max_ms':max(v['mean_ms'] for v in rows),
                     'GBs':64*16384*96*size/ms/1e6,'TFLOPs':64*16384*96*2/ms/1e9}
for v in summaries.values(): v['speedup']=summaries['fp32']['ms']/v['ms']
pathlib.Path('summary.json').write_text(json.dumps(summaries,indent=2))
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,key,title in zip(axs,['ms','TFLOPs'],['Kernel latency (ms)','Throughput (TFLOP/s; 2D convention)']):
    vals=[summaries[n][key] for n in names]
    ax.barh(['FP32','BF16','FP8 E4M3'],vals,color=['#399578','#82b8d5','#6a70bf'])
    ax.invert_yaxis();ax.set_title(title);ax.set_xlim(0,max(vals)*1.25)
    for i,v in enumerate(vals):ax.text(v,i,f' {v:.3f}',va='center')
fig.suptitle('RTX A6000 | B=64, K=16384, D=96 | FP32 arithmetic')
fig.tight_layout();fig.savefig('a6000.png',dpi=180)
lines=['# A6000 distance-kernel reproduction','',
'Remote measured on cloudsys02 GPU 1; no concurrent compute contexts at launch. B=64, K=16384, D=96; 256 threads/block. 10 warmups per format, 3 rotating rounds of 30 CUDA-event launches. Values below average the three round means.','',
'Recovered original FP32 kernel: `original_l2dist_ncu.py`. BF16 and E4M3 are reconstructed load-conversion variants, not recovered original screenshot source. Queries and arithmetic stay FP32; conversion of storage is outside timing. Seed 20261119; uniform random [0,1).','',
'| Format | mean ms | round range ms | speedup vs FP32 | effective GB/s | TFLOP/s (2D) |',
'|---|---:|---:|---:|---:|---:|']
for n,v in summaries.items():lines.append(f"| {n} | {v['ms']:.6f} | {v['min_ms']:.6f}–{v['max_ms']:.6f} | {v['speedup']:.3f} | {v['GBs']:.2f} | {v['TFLOPs']:.4f} |")
lines += ['', 'FP8 is slower than BF16 on this implementation. CUDA cuda_fp8.hpp lines 461–510 uses the software E4M3 conversion branch below SM89; the A6000 is SM86. This establishes a conversion-path difference, not a profiler attribution of all latency.',
'', 'Accuracy check: first query, first 1024 distances, compared to FP32. BF16 median relative error 0.0306%, top32 overlap 32/32; E4M3 0.5228%, 31/32. This is not ANN recall.',
'', 'Bandwidth is logical candidate bytes/time, not measured DRAM traffic. TFLOP/s follows screenshot 192 operations/candidate; including subtraction gives 288 operations/candidate. This is kernel-only, not HBF or ANNS end-to-end latency. Original screenshot timings are supplied by user and not rerun here.',
'', 'Raw result, generated CUDA, source hashes, device/software details: result.json, kernel.cu, benchmark.py.']
pathlib.Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summaries,indent=2))
