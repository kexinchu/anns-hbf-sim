"""Remote-only analysis of completed measured runs; no extrapolated HBF cost."""
import json,socket,hashlib,sys
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compact(path):
 j=read(path);assert j['complete'];w=j['window'];rows=j['rows'];start=w['start_ns'];end=w['end_ns']
 assert len(rows)==j['requests']==w['total'] and len({r['rid'] for r in rows})==len(rows)
 assert all(r['success'] for r in rows)
 got=sum(start<=r['done_ns']<end for r in rows)
 assert got==j['completed_in_window'] and abs(got/((end-start)/1e9)-j['window_qps'])<1e-9
 latency=np.array([(r['done_ns']-r['arrival_ns'])/1e6 for r in rows]);assert abs(np.quantile(latency,.99)-j['latency_ms']['p99'])<1e-8
 return dict(tag=path.parent.name,path=str(path),sha256=digest(path),kind=w['kind'],rate=w.get('rate'),seed=w.get('seed'),
   requests=len(rows),completed_qps=j['window_qps'],p99_ms=j['latency_ms']['p99'],mean_ms=j['latency_ms']['mean'],
   admission_mean_ms=j['stages']['admission']['mean_ms'],io_mean_ms=j['stages']['io']['mean_ms'],
   consumer_queue_mean_ms=j['stages']['consumer_queue']['mean_ms'],producer_mean_ms=j['stages']['producer']['mean_ms'],
   consumer_cuda_mean_ms=j['cuda_mean_ms']['consumer_cuda_ms'],h2d_cuda_mean_ms=j['cuda_mean_ms']['h2d_cuda_ms'],
   unfinished_at_window_end=sum(r['done_ns']>=end for r in rows),external_pending_at_window_end=sum(r['admit_ns']>=end for r in rows),
   drain_ms=max(0,(max(r['done_ns'] for r in rows)-end)/1e6),recall=j['recall_at10'],fraction_ge09=j['fraction_recall_ge_09'],
   mean_read_MB=j['io']['read_bytes']/len(rows)/1e6,mean_extents=j['io']['extents']/len(rows),
   mean_pages=j['io']['page_requests']/len(rows),cache_hit_fraction=j['io']['cache_hits']/j['io']['page_requests'],
   stages=j['stages'],window=w)

required=['screen6_v1','screen8_v1','refine6_v1','refine8_v1','quality6_v1','quality8_v1','load8_v1','trace8_v1']
groups={};files={}
for prefix in required:
 p=R/(prefix+'_summary.json');j=read(p);assert j['complete'],prefix
 groups[prefix]=[compact(R/r['tag']/'results.json') for r in j['results']]
 files[str(p)]=digest(p)
quality={bits:groups[f'quality{bits}_v1'][0] for bits in (6,8)}
for x in quality.values():assert x['recall']>=.95 and x['fraction_ge09']>=.9
load=groups['load8_v1'];assert len(load)==6
trace=groups['trace8_v1'];assert len(trace)==4
# Paired identity across trace instrumentation and across ordinary runtime cases.
for prefix in ('screen6_v1','screen8_v1','refine6_v1','refine8_v1','trace8_v1'):
 base=None
 for r in groups[prefix]:
  rows=read(r['path'])['rows'];identity={x['qid']:(x['candidate_position_sha256'],x['page_key_sha256'],x['output_ids'],x['output_distances']) for x in rows}
  if base is None:base=identity
  else:assert identity==base,(prefix,r['tag'])
trace_effect=[]
for rep in range(2):
 a=next(x for x in trace if x['tag'].endswith(f'trace0_pass{rep}'));b=next(x for x in trace if x['tag'].endswith(f'trace1_pass{rep}'))
 trace_effect.append(dict(repeat=rep,off_qps=a['completed_qps'],on_qps=b['completed_qps'],qps_ratio=b['completed_qps']/a['completed_qps'],off_p99_ms=a['p99_ms'],on_p99_ms=b['p99_ms']))
io_detail=[]
for r in trace:
 if 'trace1_' not in r['tag']:continue
 es=read(Path(r['path']).parent/'io_events.json')
 for e in es:assert e['enqueue_ns']<=e['start_ns']<=e['read_begin_ns']<=e['read_end_ns']<=e['copy_end_ns']
 stats={name:np.array([(e[b]-e[a])/1e3 for e in es]) for name,(a,b) in dict(native_wait=('enqueue_ns','start_ns'),pread=('read_begin_ns','read_end_ns'),copy=('read_end_ns','copy_end_ns')).items()}
 io_detail.append(dict(tag=r['tag'],extents=len(es),durations_us={k:dict(mean=float(v.mean()),p50=float(np.median(v)),p99=float(np.quantile(v,.99))) for k,v in stats.items()},
   scope='per-extent distributions, native wait includes submitter backpressure; pread includes kernel/device queue; not query latency decomposition'))
summary=dict(complete=True,groups=groups,trace_perturbation=trace_effect,io_extent_detail=io_detail,source_summary_hashes=files,
 scope='Measured GPU + O_DIRECT dual NVMe only. No HBF timing, no physical NAND attribution, no global algorithm optimality.')
(R/'FINAL_SUMMARY.json').write_text(json.dumps(summary,indent=2))
for x in load:print(x['tag'],round(x['completed_qps'],2),round(x['p99_ms'],1),x['unfinished_at_window_end'],round(x['admission_mean_ms'],2),round(x['io_mean_ms'],2))
print('TRACE',trace_effect);print('EXTENTS',io_detail)

try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Patch
 fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
 for i,bits in enumerate((6,8)):
  x=quality[bits];st=x['stages'];left=0
  parts=[('Route + candidate + descriptor',sum(st[k]['mean_ms'] for k in ('route','producer','export','descriptor','submit_bridge')),'#59a14f'),('Real storage path',st['io']['mean_ms'],'#4e79a7'),('Gather + GPU consumption',st['gather']['mean_ms']+st['consumer']['mean_ms'],'#f28e2b'),('Queue / small gaps',st['io_wait']['mean_ms']+st['consumer_queue']['mean_ms']+st['producer_queue']['mean_ms'],'#e15759')]
  for label,value,color in parts:axes[0].barh(i,value,left=left,color=color,label=label if i==0 else None);left+=value
  axes[0].text(left+2,i,f'{x["completed_qps"]:.2f} QPS',va='center')
 axes[0].set(yticks=[0,1],yticklabels=['6 B / R50k','8 B / R20k'],xlabel='Mean measured response (ms)',title='Full BIGANN-1B pipeline, 1,024 queries');axes[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2);axes[0].set_xlim(0,255)
 for seed in sorted({x['seed'] for x in load}):
  rr=sorted([x for x in load if x['seed']==seed],key=lambda x:x['rate'])
  axes[1].plot([x['rate'] for x in rr],[x['completed_qps'] for x in rr],'o-',label=f'seed {seed}')
 axes[1].plot([0,40],[0,40],'--',color='gray',label='arrival = completion')
 axes[1].set(xlabel='Offered queries/s',ylabel='Window completions/s',title='Actual 60 s open-loop runs',xlim=(0,40),ylim=(0,40));axes[1].legend(fontsize=8)
 fig.savefig(R/'bottleneck_summary.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for ax,seed in zip(axes,sorted({x['seed'] for x in load})):
  for x in sorted([x for x in load if x['seed']==seed],key=lambda x:x['rate']):
   w=x['window'];bs=w['backlog']
   ax.plot([(b['time_ns']-w['start_ns'])/1e9 for b in bs],[b['arrived']-b['completed'] for b in bs],label=f'{x["rate"]:g} arrivals/s')
  ax.axvline(60,color='gray',linestyle='--',label='arrival window ends')
  ax.set(xlabel='Seconds since arrival epoch (including drain)',ylabel='Arrived but unfinished queries',title=f'Measured backlog, seed {seed}');ax.legend(fontsize=8)
 fig.savefig(R/'load_queue.png',dpi=180);plt.close(fig)
 # Actual host intervals; CUDA events are deliberately not given invented timestamps.
 tr=next(x for x in trace if 'trace1_pass0' in x['tag']);rows=read(tr['path'])['rows'][:8];origin=min(r['arrival_ns'] for r in rows)
 fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
 spans=[('Candidate + descriptors','producer_start_ns','io_submit_ns','#59a14f'),('Actual I/O','io_submit_ns','io_return_ns','#4e79a7'),('Gather','io_return_ns','gather_done_ns','#b07aa1'),('Consumer ready wait','consumer_enqueue_ns','consumer_start_ns','#e15759'),('H2D + GPU consumer + result','consumer_start_ns','done_ns','#f28e2b')]
 for i,r in enumerate(rows):
  for name,a,b,c in spans:ax.broken_barh([((r[a]-origin)/1e6,(r[b]-r[a])/1e6)],(i-.35,.7),facecolors=c)
 ax.set(yticks=range(len(rows)),yticklabels=[f'request {r["rid"]}, q{r["qid"]}' for r in rows],xlabel='Measured monotonic time from first request (ms)',title='Real native GPU + dual-NVMe request timeline (host envelopes)');ax.invert_yaxis();ax.legend(handles=[Patch(color=c,label=n) for n,a,b,c in spans],fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
 fig.savefig(R/'timeline.png',dpi=180);plt.close(fig)
except ImportError as e:print('PLOT_UNAVAILABLE',str(e))
print('ANALYSIS COMPLETE',flush=True)
