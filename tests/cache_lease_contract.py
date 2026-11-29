"""Declarative ownership oracle: invalidation cannot revoke a live result lease."""
import copy,json,pathlib,subprocess,sys
expected=[]
for phase,protected,fillable,blocked,visible,a2 in [
 ('both-pinned',2,0,1,1,101),('one-of-two-released',2,0,1,1,101),
 ('invalidated-still-pinned',2,0,1,0,101),('last-reference-released',1,1,0,0,0),
 ('reused-with-live-pin',2,0,1,0,0)]:
 expected.append(dict(phase=phase,protected=protected,fillable=fillable,blocked=blocked,a_visible=visible,a2=a2,b=200))
expected += [dict(phase='independent-bank',protected=3,other=100,replacement=300,old_b=200,premature_rejected=1,stale_rejected=1),
 dict(phase='invalidate-all',protected=3,replacement=300,old_b=200,other=100),dict(phase='drained',protected=0,filling=0,bytes=0)]
def check(rows):
 assert json.dumps(rows,sort_keys=True)==json.dumps(expected,sort_keys=True),'lease ownership or data-preservation mismatch'
if __name__=='__main__':
 r=subprocess.run([sys.argv[1]],capture_output=True,text=True,timeout=30)
 if len(sys.argv)>2:
  p=pathlib.Path(sys.argv[2]);p.mkdir(parents=True,exist_ok=True);(p/'stdout.jsonl').write_text(r.stdout);(p/'stderr.txt').write_text(r.stderr)
 assert r.returncode==0,r.stderr
 rows=[json.loads(l) for l in r.stdout.splitlines()];check(rows)
 negatives=0
 for i,row in enumerate(rows):
  for key,value in row.items():
   if key=='phase':continue
   bad=copy.deepcopy(rows);bad[i][key]=value+1
   try:check(bad)
   except AssertionError:negatives+=1
   else:raise AssertionError('corrupt ownership accepted')
 print(f'PASS: {len(rows)} ownership phases, {negatives} corrupted observations rejected; no device timing claim')
