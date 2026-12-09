import json,math
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description='Compare full archived live-v1 records, not hardware calibration')
p.add_argument('--out',type=Path,required=True);args=p.parse_args()
root=Path(__file__).resolve().parents[2];out=args.out
a=json.loads((root/'calibration/live-v1/replay-reference/anns-records.json').read_text());b=json.loads((out/'records.json').read_text())
assert len(a)==len(b)==320
errors=[]
def compare(x,y,path):
 if isinstance(x,dict):
  assert x.keys()==y.keys(),path
  for k in x:compare(x[k],y[k],path+'/'+k)
 elif isinstance(x,list):
  assert len(x)==len(y),path
  for i,(u,v) in enumerate(zip(x,y)):compare(u,v,path+'/'+str(i))
 elif isinstance(x,(float,int)) and not isinstance(x,bool):
  assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-7),(path,x,y)
 else:assert x==y,(path,x,y)
compare(a,b,'records')
old=json.loads((root/'calibration/live-v1/replay-reference/anns-batches.json').read_text());new=json.loads((out/'batches.json').read_text());compare(old,new,'batches')
v=json.loads((out/'verdict.json').read_text());assert v['hardware_accepted'] is False
report={'passed':True,'single_query_records':len(b),'batch_records':len(new),'numeric_rtol':1e-10,'numeric_atol':1e-7,'hardware_accepted':False,'scope':'full archived live-v1 CPU trace replay regression, not GPU search'}
(out/'regression-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
