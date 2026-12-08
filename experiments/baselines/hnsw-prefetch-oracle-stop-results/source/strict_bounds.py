import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent;D=R/'multiquery';sys.path.insert(0,str(R))
import candidate_twophase_experiment as E
g=json.loads((D/'shared_gpu_final_profile.json').read_text());u=json.loads((D/'upper_work_counts.json').read_text())['splits']['confirmation527']['rows']
q=E.load('confirmation527');ks=[];works=[]
curve=g['persistent_exact_cost_by_count'];ns=sorted(map(int,curve))
for x,z in zip(q,u):
 assert x['query_id']==z['query_id']
 counts=list(z['distance_counts'])+[0]+x['compute_counts'][1:]
 ks.append(sum(n>0 for n in counts))
 works.append(sum(float(np.interp(n,ns,[curve[str(k)] for k in ns])) for n in counts if n))
tab=g['services']['exact']['duration_us_by_batch'];alpha=min(float(t)/int(b) for b,t in tab.items());dmin=min(tab.values())
out=dict(scope='mathematical relaxation within fixed measured service-curve model, not hardware bound; clairvoyant zero prediction and no I/O; cannot conclude achievability',queries=len(q),mean_exact_tasks=float(np.mean(ks)),min_batch_duration_us=dmin,min_gpu_time_per_task_us=alpha,query_chain_lower_bound_mean_us=float(np.mean(ks))*dmin,query_chain_lower_bound_p99_us=float(np.quantile(ks,.99))*dmin,asymptotic_batch_QPS_upper_bound=1e6/(alpha*np.mean(ks)),active32_chain_QPS_upper_bound=32e6/(np.mean(ks)*dmin),persistent_mean_exact_work_us=float(np.mean(works)),persistent_asymptotic_QPS_upper_bound=1e6/np.mean(works),notes='Closed-loop finite completion windows can differ from the asymptotic average work bound due to mix and boundary effects. No greedy zero-I/O replay certifies optimal scheduling.')
Path('strict_bounds.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
