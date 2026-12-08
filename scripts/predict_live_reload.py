"""Blind transfer check; C3 coefficients remain untouched. No fitting."""
import argparse,pathlib,json,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from anns_live import LiveEngine
from payload_model import Config
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args();cfg=Config(**json.loads(pathlib.Path(a.model).read_text())['config']);rows=[json.loads(s) for s in pathlib.Path(a.input).read_text().splitlines()];results=[]
for r in rows:
 n=r['target_sectors'];m=r['noise_sectors'];order=np.random.default_rng(r['seed']+n).permutation(n).tolist()
 def stage(name,seq):return dict(id=name,kind='payload',streams=[[tuple(seq[k:k+32]) for k in range(0,len(seq),32)]])
 phases=[stage('prime',order)]
 if m:phases.append(stage('noise',list(range(1000000,1000000+m))))
 phases.extend([stage('first',order),stage('hot',order)]);j=dict(id=0,sm=0,arrival_ns=0,stages=phases);v=LiveEngine(cfg).run([j],policy=r['policy'])
 for name,key in [('first','first_reload_ns'),('hot','hot_ns')]:
  e=next(s for s in v['stages'] if s.get('stage')==name);pred=e['end_ns']-e['start_ns'];obs=float(np.median([s[key] for s in r['samples']]))
  results.append(dict(seed=r['seed'],target=n,noise=m,policy=r['policy'],phase=name,predicted_ns=pred,observed_ns=obs,error=abs(pred-obs)/obs))
groups=[]
for n in sorted({v['target'] for v in results}):
 for pol in ['ca','cg']:
  for phase in ['first','hot']:
   es=[v['error'] for v in results if v['target']==n and v['policy']==pol and v['phase']==phase];med=float(np.median(es));p95=float(np.quantile(es,.95));groups.append(dict(target=n,policy=pol,phase=phase,median_error=med,p95_error=p95,passed=med<=.1 and p95<=.2))
result=dict(parameter_refit=False,groups=groups,all_groups_passed=all(g['passed'] for g in groups),hardware_accepted=False,physical_capacity=None,records=results);pathlib.Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(groups,indent=2))
