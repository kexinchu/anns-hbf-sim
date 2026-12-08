"""Run on kexin-server only; summarize immutable actual measurements."""
import json, socket
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
assert socket.gethostname() == 'kexin-server'
r = Path(__file__).resolve().parent
load = lambda p: json.loads(p.read_text())
tags = ['quality_shared_v1','quality_partition_v1','quality_uring_v1',
        'quality_registered_v1','quality_cache_v1','demand_diagnostic_v1',
        'load_shared1_v1','load_optimized1_v1','load_optimized2_v1','load_shared2_v1',
        'privileged_repro_v1','privileged_lowload_v1','reallocate_confirm_v1','reallocate_load_v1']
rows=[]
def summarize(tag,c):
    j=load(r/c['tag']/'results.json'); assert j['complete']
    w=j['window']; n=j['requests']
    cpu=w['process_cpu']
    row=dict(suite=tag,tag=c['tag'],source_result=str(r/c['tag']/'results.json'),requests=n,qps=j['window_qps'],drained_qps=j['drained_qps'],
             p99_ms=j['latency_ms']['p99'],mean_ms=j['latency_ms']['mean'],
             user_ms_per_query=cpu['user_s']*1000/n,system_ms_per_query=cpu['system_s']*1000/n,
             io_mean_ms=j['stages']['io']['mean_ms'],recall=j['recall_at10'],
             cache_hit_fraction=j['io']['cache_hits']/j['io']['page_requests'],
             read_bytes=j['io']['read_bytes'],config=c['config'],
             backlog_end=n-j['completed_in_window'],
             drain_after_s=(w.get('drain_end_ns',w['end_ns'])-w['end_ns'])/1e9)
    rows.append(row)
for tag in tags:
    s=load(r/(tag+'_summary.json')); assert s['complete']
    for c in s['results']:summarize(tag,c)
(r/'FINAL_SUMMARY.json').write_text(json.dumps(dict(complete=True,covered_suites=tags,rows=rows,scope='All cases of the listed actual confirmation/load suites. Development screens and correctness tests have separate certificates. Preserve device-state drift and overloaded queues. No steady-capacity or NAND service-time claim.'),indent=2))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
j=load(r/'quality_uring_v1_timeline_independent_audit.json')['cases'][0]
b=j['bins']; x=[v['start_s'] for v in b]
ax[0].step(x,[v['completed']/(v['end_s']-v['start_s']) for v in b],where='post',color='#2563eb');ax[0].set_ylabel('Completed queries/s')
for d,color in [('0','#0d9488'),('1','#dc2626')]:
    ax[1].plot(x,[v['disks'][d]['read_await_ms_interval_mean'] for v in b],'-o',label='NVMe '+d,color=color)
ax[1].set_ylabel('Block read await (ms)');ax[1].legend()
ax[2].plot(x,[v['cpu_busy_mean_pct'] for v in b],'-o',color='#7c3aed');ax[2].set_ylabel('Whole-host CPU busy (%)');ax[2].set_xlabel('Seconds from query cohort start')
fig.suptitle('Actual slow state: completion-path delay on NVMe 1\nBlock await includes queueing; it is not NAND-only service time')
fig.tight_layout();fig.savefig(r/'slow_state_timeline.png',dpi=170);fig.savefig(r/'slow_state_timeline.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
for pair,ax in enumerate(axes,1):
    for kind,color in [('shared','#64748b'),('optimized','#2563eb')]:
        tag=f'load_{kind}{pair}_v1';c=load(r/(tag+'_summary.json'))['results'][0];j=load(r/c['tag']/'results.json');w=j['window'];b=w['backlog'];start=w['start_ns']
        ax.plot([(v['time_ns']-start)/1e9 for v in b],[v['arrived']-v['completed'] for v in b],label=kind,color=color)
    ax.axvline(120,color='#dc2626',linestyle='--',label='Arrivals stop');ax.set_xlabel('Seconds since arrivals begin');ax.set_title(f'Matched pair {pair}');ax.legend()
axes[0].set_ylabel('Arrived but unfinished queries')
fig.suptitle('Nominal 35 queries/s for 120 s; all arrivals retained and drained\nWindow throughput alone hides post-window slow states')
fig.tight_layout();fig.savefig(r/'abba_backlog.png',dpi=170);fig.savefig(r/'abba_backlog.pdf');plt.close(fig)
print(json.dumps(rows,indent=2))
