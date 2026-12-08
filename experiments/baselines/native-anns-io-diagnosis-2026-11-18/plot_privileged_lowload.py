"""Plot one actual workload and its clock-aligned root evidence; remote only."""
import json,socket
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
assert socket.gethostname()=='kexin-server'
r=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
s=load(r/'privileged_lowload_v1_same_run_states_independent_audit.json')
j=load(Path(s['source_result']));assert j['complete']
b=load(Path(s['source_bpf']));w=j['window'];start=w['start_ns'];end=w['drain_end_ns'];elapsed=(end-start)/1e9
edges=np.arange(0,elapsed,10.);edges=np.r_[edges,elapsed]
counts=np.histogram([(v['done_ns']-start)/1e9 for v in j['rows']],bins=edges)[0]
intervals=[v for v in b['intervals'] if v['start_ns']>=start and v['end_ns']<=end]
smart=[json.loads(v) for v in Path(s['source_smart']).read_text().splitlines()]
smart=[v for v in smart if start<=v['monotonic_ns']<=end]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(4,1,figsize=(11,10),sharex=True)
ax[0].stairs(counts/np.diff(edges),edges,color='#2563eb',label='Completed queries/s')
ax[0].hlines(20,0,480,colors='#64748b',linestyles='--',label='Nominal arrival rate')
ax[0].set_ylabel('Queries / second');ax[0].legend(loc='upper left')
for minor,label,color in [('0','NVMe 0','#0d9488'),('2','NVMe 1','#dc2626')]:
    vals=[v for v in intervals if v['devices_by_first_minor'].get(minor,{}).get('driver_mean_ms') is not None]
    ax[1].plot([((v['start_ns']+v['end_ns'])/2-start)/1e9 for v in vals],
               [v['devices_by_first_minor'][minor]['driver_mean_ms'] for v in vals],label=label,color=color)
ax[1].set_ylabel('Issue to completion (ms)');ax[1].legend(loc='upper left')
bb=w['backlog'];ax[2].plot([(v['time_ns']-start)/1e9 for v in bb],
                         [v['arrived']-v['completed'] for v in bb],color='#7c3aed')
ax[2].set_ylabel('Unfinished queries')
xx=[(v['monotonic_ns']-start)/1e9 for v in smart]
tt=[v['/dev/nvme1'].get('temperature_kelvin',np.nan)-273.15 for v in smart]
ax[3].plot(xx,tt,'o-',markersize=2,color='#ea580c');ax[3].set_ylabel('NVMe 1 SMART temp (C)')
ax[3].set_xlabel('Seconds since arrivals begin')
first_bpf=min(v['start_ns'] for v in intervals);last_bpf=max(v['end_ns'] for v in intervals)
for k,lo,hi in ((1,(first_bpf-start)/1e9,(last_bpf-start)/1e9),(3,min(xx),max(xx))):
    ax[k].axvspan(0,lo,color='#e5e7eb')
    ax[k].axvspan(hi,elapsed,color='#e5e7eb')
for a in ax:
    a.axvline(480,color='#64748b',linestyle=':',alpha=.7)
    a.set_xlim(0,elapsed)
fig.suptitle('Same real ANNS run: slowdown occurs after driver issue\n20 queries/s for 480 s; all 9,590 arrivals returned; gray: outside retained root observations')
fig.tight_layout();fig.savefig(r/'privileged_lowload_timeline.png',dpi=160);fig.savefig(r/'privileged_lowload_timeline.pdf')
print('saved',elapsed,'seconds',j['requests'],'queries')
