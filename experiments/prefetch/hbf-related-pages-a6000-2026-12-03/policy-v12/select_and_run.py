import json,subprocess,statistics as st,os
from pathlib import Path
p=Path(__file__).resolve().parent;os.chdir(p)
def run(B,lo,hi,k0,k1,name):
 with open(name+'.log','w') as log:subprocess.run(['python3','guard.py','./cosim_hbxim',str(B),str(lo),str(hi),str(k0),str(k1),name],stdout=log,stderr=subprocess.STDOUT,check=True)
run(8,88,96,0,9,'tune')
r=[json.loads(x) for x in open('tune.jsonl')]
s=[]
for k in range(10):
 a=[x for x in r if x['k']==k];assert len(a)==8
 s.append(dict(policy=k,mean_ms=st.mean(x['latency_ps'] for x in a)/1e9,recall=st.mean(x['recall'] for x in a),pages=st.mean(x['pages'] for x in a),rounds=st.mean(x['rounds'] for x in a)))
eligible=[x for x in s if x['policy']>=2 and x['recall']>=.95]
chosen=[x['policy'] for x in sorted(eligible,key=lambda x:(x['mean_ms'],x['policy']))[:2]]
assert len(chosen)==2,'fewer than two quality-qualified bounded policies'
Path('FROZEN_SELECTION.json').write_text(json.dumps(dict(tune_queries=list(range(88,96)),tune=s,selected=chosen,holdout=list(range(144,176)),selection='lowest mean response among bounded candidates with recall>=95%',fixed_before_validation=True),indent=2))
print('FROZEN',chosen,flush=True)
policies=[0,1]+chosen
for rep in range(2):
 for k in (policies if rep==0 else list(reversed(policies))):
  run(8,144,176,k,k,f'validation-r{rep}-p{k}')
  print('VALIDATED',rep,k,flush=True)
for k in [0,chosen[0]]:run(1,144,152,k,k,f'b1-p{k}')
Path('RUN_COMPLETE').touch()
