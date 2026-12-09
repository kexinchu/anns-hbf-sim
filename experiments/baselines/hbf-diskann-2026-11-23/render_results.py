import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
s=json.loads(Path('graph_summary.json').read_text())['rows']
p=json.loads(Path('pipeline_summary.json').read_text())
st=json.loads(Path('staging_summary.json').read_text())
profiles=json.loads(Path('profile_summary.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
b=[r['B'] for r in s]
ax[0].plot(b,[r['mean_batch_wall_ms'] for r in s],'o-',label='Measured host/PCIe/GPU, 1 context')
ax[0].plot(b,[r['wall4096_ms']*r['B']/4096 for r in p],'o-',label='Measured host/PCIe/GPU, 4 contexts')
ax[0].plot(b,[r['wall4096_ms']*r['B']/4096 for r in st],'o-',label='Measured native device staging, 4 contexts')
ax[0].plot(b,[r['all_cold_bandwidth_ms_per_batch'] for r in s],'s--',label='Model: all-cold bytes / 3 TB/s')
ax[0].plot(b,[r['cache_bandwidth_ms_per_batch'] for r in s],'s--',label='Model: bounded cache bytes / 3 TB/s')
ax[0].plot(b,[r['cache_service_tau5_ms_per_batch'] for r in s],'d--',label='Model: serial waves, 5 us page latency')
ax[0].set(xscale='log',yscale='log',xlabel='Total query window B',ylabel='ms per B queries (amortized)',title='Different evidence: measured pipeline vs HBF models')
ax[0].legend(fontsize=7);ax[0].grid(alpha=.2)
labels=[f'C={r["C"]}, B={r["B"]}' for r in profiles]
kernel=[r['kernel_union_ms_per_batch']/r['profile_wall_ms_per_batch']*100 for r in profiles]
copy=[(r['device_union_ms_per_batch']-r['kernel_union_ms_per_batch'])/r['profile_wall_ms_per_batch']*100 for r in profiles]
outside=[r['wall_outside_device_ms_per_batch']/r['profile_wall_ms_per_batch']*100 for r in profiles]
ax[1].bar(labels,kernel,label='Kernel active (union)')
ax[1].bar(labels,copy,bottom=kernel,label='Copy active outside kernels')
ax[1].bar(labels,outside,bottom=[a+b for a,b in zip(kernel,copy)],label='Outside recorded kernels/copies')
ax[1].set(ylabel='Fraction of profiled wall time (%)',title='Nsight Systems: device activity, not FLOP utilization')
ax[1].legend(fontsize=8);ax[1].tick_params(axis='x',rotation=20)
fig.savefig('graph_bottleneck.png',dpi=180)
fig.savefig('graph_bottleneck.svg')
lines=['| B | C1 full 4096 (ms) | C4 full 4096 (ms) | C4 gain | all-cold BW per B (ms) | cached BW per B (ms) | cold waves per B |', '|---:|---:|---:|---:|---:|---:|---:|']
for r,t in zip(s,p):lines.append(f'| {r["B"]} | {r["queue4096_wall_ms"]:.2f} | {t["wall4096_ms"]:.2f} | {r["queue4096_wall_ms"]/t["wall4096_ms"]:.3f}x | {r["all_cold_bandwidth_ms_per_batch"]:.4f} | {r["cache_bandwidth_ms_per_batch"]:.4f} | {r["mean_cold_waves"]:.1f} |')
lines+=['','Profiled timing includes profiler overhead; two measured repetitions after one warmup.','| C | B | Wall ms | GPU kernel union ms | Copy union ms | Device union ms | Outside device ms |','|---:|---:|---:|---:|---:|---:|---:|']
for r in profiles:lines.append(f'| {r["C"]} | {r["B"]} | {r["profile_wall_ms_per_batch"]:.3f} | {r["kernel_union_ms_per_batch"]:.3f} | {r["copy_union_ms_per_batch"]:.3f} | {r["device_union_ms_per_batch"]:.3f} | {r["wall_outside_device_ms_per_batch"]:.3f} |')
lines+=['','Native COPY_DATA control; exact IDs equal to default.','| B | Staging queue4096 ms | Zero-copy queue4096 ms |','|---:|---:|---:|']
for r,t in zip(st,p):lines.append(f'| {r["B"]} | {r["wall4096_ms"]:.3f} | {t["wall4096_ms"]:.3f} |')
lines+=['','Device staging profiles (representative first B queries, two profiled repetitions).','| B | Wall ms | Device-local graph kernels union ms | copy_page union ms | CUDA copies union ms |','|---:|---:|---:|---:|---:|']
for r in json.loads(Path('profile_stage_summary.json').read_text()):lines.append(f'| {r["B"]} | {r["profile_wall_ms_per_batch"]:.3f} | {r["non_copy_kernel_union_ms_per_batch"]:.3f} | {r["copy_page_kernel_union_ms_per_batch"]:.3f} | {r["copy_union_ms_per_batch"]:.3f} |')
Path('result_tables.md').write_text('\n'.join(lines)+'\n')
