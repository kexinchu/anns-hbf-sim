import socket,json,csv,subprocess
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;O=P/'results';D=P.parent/'hbf-outofcore-2026-11-20'
keys=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','dram__throughput.avg.pct_of_peak_sustained_elapsed','sm__throughput.avg.pct_of_peak_sustained_elapsed','launch__registers_per_thread','launch__grid_size','sm__warps_active.avg.pct_of_peak_sustained_active']
out=[]
for mode in ('native','compiled'):
 rr=list(csv.DictReader(open(O/f'profile_{mode}.csv')));units=rr[0]
 for r in rr[1:]:out.append(dict(mode=mode,kernel=r['Kernel Name'],metrics={k:dict(value=r[k],unit=units[k]) for k in keys}))
(O/'profile_summary.json').write_text(json.dumps(out,indent=2))
counts=np.load(D/'producer/data/imi-layout.npz')['counts'];cells=np.load(D/'frozen_cells.npy');N=counts[cells].sum(axis=1)
validation=json.load(open(P/'profile_native_validation.json'));assert validation['scan_count']==int(N.max())
version=subprocess.check_output(['git','-C',str(P/'cuvs-official'),'rev-parse','HEAD'],text=True).strip()
with (O/'REPORT.md').open('a') as f:
 f.write('\n## 硬件计数器补充：同一个长列表查询\n\n')
 f.write(f'官方源码 commit `{version}`，与已安装 libcuvs 构建标识一致。调用入口可对照 [官方实现](https://github.com/rapidsai/cuvs/blob/{version}/cpp/src/neighbors/ivf_pq/ivf_pq_search.cuh)。\n\n')
 f.write(f"Profiler选择固定查询集内扫描量最大的查询，局部qid={validation['qid']}，扫描{validation['scan_count']:,}条编码。它用于解释机制，不代表全查询平均；下表时间仅属于被profile内核，不能替代未插桩计时。计数器需管理员权限，通过既有NOPASSWD运行ncu，没有修改系统设置。\n\n")
 f.write('|核|时间|DRAM读|DRAM写|DRAM吞吐占峰值|SM吞吐指标|grid blocks|\n|:--|--:|--:|--:|--:|--:|--:|\n')
 for r in out:
  label='原生融合LUT/ADC' if r['mode']=='native' else ('紧凑LUT' if r['kernel']=='lut' or 'void lut(' in r['kernel'] else '紧凑shared ADC')
  vals=[r['metrics'][k]['value']+' '+r['metrics'][k]['unit'] for k in keys[:5]]+[r['metrics']['launch__grid_size']['value']]
  f.write('|'+label+'|'+'|'.join(vals)+'|\n')
 f.write(f'\n全4096查询合计扫描 {int(N.sum()):,} 条PQ编码；8字节紧凑表示的逻辑代码字节量为 {int(N.sum())*8/1e9:.3f} GB，16字节原生布局为 {int(N.sum())*16/1e9:.3f} GB。这些总量是逻辑输入字节，不是全运行的DRAM计数器实测。\n\n')
 f.write('原生核的16字节布局有可观的填充流量；在这个长列表查询上，block划分也不同。单查询计数器足以说明“原生实现仍可能受布局流量和执行形状限制”，但不能把SM吞吐指标等同于FP32/FMA峰值利用率，也不能据此声称整个查询集已达HBM带宽上限。\n')
 sizes=counts[cells[validation['qid']]]
 f.write(f"\n该查询的317个探测list长度：最大{int(sizes.max()):,}，中位数{float(np.median(sizes)):.0f}，均值{float(sizes.mean()):.0f}。原生此次选择317个1024线程block，而紧凑ADC按4096候选分块产生4554个256线程block。这与长list执行不均衡的解释相容，不能只把原生耗时差归因于Python；该解释局限于这个profile配置。\n")
s=json.load(open(O/'summary.json'));B=[x['B'] for x in s]
fig,ax=plt.subplots(1,3,figsize=(15,4.2),constrained_layout=True)
for key,label in [('old_candidate_gpu_ms','Previous composed path'),('candidate_gpu_ms','Integrated C++ path')]:ax[0].plot(B,[x[key] for x in s],'-o',label=label)
for key,label in [('old_group_ms','Previous grouping'),('group_ms','Integrated CUB + consumer metadata')]:ax[1].plot(B,[x[key] for x in s],'-o',label=label)
for key,label in [('old_model_ms','Previous overlap model'),('model_overlap_ms','New overlap model'),('hbf_ms','3 TB/s link service model')]:ax[2].plot(B,[x[key] for x in s],'-o',label=label)
for a in ax:a.set_xscale('log',base=2);a.set_xticks(B,labels=B,rotation=45);a.set_xlabel('Batch size');a.set_ylabel('ms / batch');a.grid(alpha=.25);a.legend(fontsize=7)
ax[0].set_title('Measured candidate stages');ax[1].set_title('Measured complete grouping stage');ax[2].set_title('Modeled endpoint, not physical HBF')
fig.savefig(O/'comparison.png',dpi=160)
print(json.dumps(out,indent=2))
