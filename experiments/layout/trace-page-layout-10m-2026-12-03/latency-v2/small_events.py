import json,sys,subprocess,importlib.util,copy,os
from pathlib import Path
import numpy as np
from trace_io import P,Exporter,read_trace
from cache_reference import search
V1=Path(os.environ.get('V1_PATH',str(P.parent/'latency-v1')))
sys.path.insert(0,str(V1.parent))
# Independently retained page/score/frame checker from V1, with navigation added below.
spec=importlib.util.spec_from_file_location('previous_event_checker',V1/'small_validation.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def validate(events,traces,inv,frames,cache=4<<20):
 old.validate(events,traces,inv,frames,cache)
 scored=[set() for _ in traces];admitted=[set() for _ in traces];per={};seen=[]
 for e in events:
  qi=e['q'];ep=e['epoch'];p=e['page'];kind=e['event']
  if kind=='score_done':scored[qi].update(int(v) for v in traces[qi]['waves'][ep]['ids'] if int(inv[v])//3==p)
  elif kind=='nav_admit':
   v=e['id'];assert v in scored[qi] and v not in admitted[qi];assert v in traces[qi]['waves'][ep]['nav'];admitted[qi].add(v);per.setdefault((qi,ep),[]).append(v)
  elif kind=='epoch_known':assert set(map(int,traces[qi]['waves'][ep]['parents']))<=admitted[qi]
  elif kind=='query_done':seen.append(qi)
 for qi,t in enumerate(traces):
  for ep,w in enumerate(t['waves']):assert per.get((qi,ep),[])==list(w['nav'])
 assert len(seen)==len(traces)

def main():
 out=P/'events_small';out.mkdir(exist_ok=True);rng=np.random.default_rng(404);n=97;d=8;g=rng.integers(0,n,(n,8),dtype='u4');g[:,0]=(np.arange(n)+1)%n;x=rng.integers(-3,4,(n,d)).astype('f4');queries=rng.integers(-2,3,(3,d)).astype('f4');perm=rng.permutation(n).astype('u4');inv=np.empty(n,'u4');inv[perm]=np.arange(n,dtype='u4');inv.tofile(out/'inverse.bin');ex=Exporter(x,g)
 (out/'cost.txt').write_text('S 1 10000\nS 96 960000\nM 1 30000\nM 4096 30000\nC 1 10000\nC 4096 10000\n')
 rows=[];proof=None
 for mode,flag in [('A',0),('Ac',2),('B',1),('C',1)]:
  paths=[];traces=[]
  for qi,q in enumerate(queries):
   f=out/f'{mode}-{qi}.bin';answers,stats=ex.run(q,(perm,inv,3),24,4,flag,f);t=read_trace(f);ref=search(x,g,q,perm,inv,24,4,mode);assert list(answers)==ref['answers'];assert len(t['waves'])==len(ref['waves'])
   for w,v in zip(t['waves'],ref['waves']):
    for a,b in [('parents','parents'),('required','required'),('fresh','fresh'),('ids','computed'),('nav','admitted')]:assert list(w[a])==v[b],(mode,qi,a)
    assert list(w['scores'])==v['scores']
   paths.append(str(f));traces.append(t)
  lst=out/f'{mode}.list';lst.write_text('\n'.join(paths)+'\n')
  for frames in [1,4,16]:
   for overlap in [0,1]:
    name=f'{mode}-f{frames}-o{overlap}';dest=out/(name+'.jsonl');ledger=out/(name+'.events');args=[str(P/'replay'),str(lst),str(out/'inverse.bin'),str(dest),str(ledger),'2',str(frames),str(overlap),str(out/'cost.txt'),'2720000','1','4',str(min(frames,8))]
    r=subprocess.run(args,capture_output=True,text=True,timeout=120);assert r.returncode==0,(name,r.stderr);events=[json.loads(l) for l in ledger.read_text().splitlines()];validate(events,traces,inv,frames);rows.append(dict(name=name,pass_=True))
    if mode=='Ac' and frames==4 and overlap==1:proof=(events,traces)
 events,traces=proof;bad=copy.deepcopy(events);idx=next(i for i,e in enumerate(bad) if e['event']=='nav_admit');bad[idx]['id']=n+1
 try:validate(bad,traces,inv,4)
 except AssertionError:pass
 else:raise AssertionError('invalid navigation mutation accepted')
 bad=copy.deepcopy(events);idx=next(i for i,e in enumerate(bad) if e['event']=='score_done');bad.pop(idx)
 try:validate(bad,traces,inv,4)
 except AssertionError:pass
 else:raise AssertionError('missing cached distance mutation accepted')
 (out/'validation.json').write_text(json.dumps(dict(pass_=True,trace_cases=12,event_cases=len(rows),negative_cases=2,rows=rows),indent=2));print('PASS',len(rows),'event runs and2negative cases')
if __name__=='__main__':main()
