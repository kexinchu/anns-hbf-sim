from pathlib import Path
import json,sqlite3,numpy as np
P=Path(__file__).resolve().parent;v=json.loads((P/'nsys_samples.json').read_text());c=sqlite3.connect(P/'retirement_profile_v2.sqlite')
rows=c.execute('select s.value,k.start,k.end,k.gridX,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start').fetchall()
obs=[r for r in rows if r[0]=='observe_probe'];score=[r for r in rows if r[0]=='fused'][1:];assert len(obs)==len(score)==len(v['samples']);ratio=v['ns_per_cycle'];out=[]
for sample,o,w in zip(v['samples'],obs,score):
 assert w[3]==sample['pages'] and o[1]<w[1] and w[1]<o[2],('nonoverlapping',sample,o,w)
 stamp=np.array(sample['cycles'])*ratio;inside=sample['meta'][1]*ratio;overhead=o[2]-o[1]-inside
 lower=(w[2]-o[2])+(inside-stamp);upper=w[2]-o[1]-stamp
 out.append(dict(split=sample['split'],pages=sample['pages'],rep=sample['rep'],worker_duration_ns=w[2]-w[1],observer_overhead_ns=overhead,lower_lead_ns=lower.tolist(),upper_lead_ns=upper.tolist()))
summary=[]
for split in [0,1]:
 for p in range(1,33):
  rs=[r for r in out if r['split']==split and r['pages']==p];lo=np.array([r['lower_lead_ns'] for r in rs]);hi=np.array([r['upper_lead_ns'] for r in rs]);summary.append(dict(split=split,pages=p,mean_lower_ns=lo.mean(axis=0).tolist(),mean_upper_ns=hi.mean(axis=0).tolist(),mean_kernel_ns=float(np.mean([r['worker_duration_ns'] for r in rs])),overhead_min_ns=min(r['observer_overhead_ns'] for r in rs),overhead_max_ns=max(r['observer_overhead_ns'] for r in rs)))
r=dict(scope='Kernel-end anchored observed retirement bounds. Observer entry prologue offset lies between0 and kernel duration minus measured interior; timing clock agreement must be validated.',ns_per_cycle=ratio,samples=out,summary=summary)
(P/'profile_analysis.json').write_text(json.dumps(r,indent=2));print('Clock ns/cycle',ratio,'observer overhead minmax',min(x['observer_overhead_ns'] for x in out),max(x['observer_overhead_ns'] for x in out))
print([(x['split'],x['pages'],[round(min(x[k]),2),round(max(x[k]),2)] if False else [round(min(x['mean_lower_ns']),2),round(max(x['mean_lower_ns']),2),round(min(x['mean_upper_ns']),2),round(max(x['mean_upper_ns']),2)]) for x in summary if x['pages'] in [1,8,16,32]])
