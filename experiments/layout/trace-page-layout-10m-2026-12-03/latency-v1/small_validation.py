import sys,json,copy,subprocess,heapq
from pathlib import Path
import numpy as np
from trace_io import P,Exporter,read_trace
sys.path.insert(0,str(P.parent));from runner import Engine

def reference(x,g,q,layout,L,width,extra):
 perm,inv,cap=layout;n=len(x);seen=set();expanded=set();loaded=set();front=[];best=[];waves=[]
 def fetch(parents,required):
  required=sorted(set(required));fresh=[];ids=[];scores=[]
  for v in required:
   p=int(inv[v])//cap
   if p not in loaded:loaded.add(p);fresh.append(p)
  def score(v):
   if v in seen:return
   seen.add(v);ip=sum(float(a)*float(b) for a,b in zip(x[v],q));ids.append(v);scores.append(ip);z=(-ip,v)
   if len(best)<L or z<best[-1]:best.append(z);best.sort();del best[L:];heapq.heappush(front,z)
  for v in required:score(v)
  demanded=len(ids)
  if extra:
   for p in sorted(fresh):
    for j in range(p*cap,min(n,(p+1)*cap)):score(int(perm[j]))
  waves.append(dict(parents=parents,required=required,fresh=sorted(fresh) if extra else fresh,ids=ids,demand=demanded,scores=scores))
 fetch([],list(range(0,n,n//4)))
 while front:
  parents=[]
  while len(parents)<width and front:
   if len(best)==L and front[0]>best[-1]:front.clear();break
   _,v=heapq.heappop(front)
   if v not in expanded:expanded.add(v);parents.append(v)
  if not parents:break
  fetch(parents,[int(w) for v in parents for w in g[v] if w not in seen])
 return waves,np.array([v for _,v in best[:10]],'u4')

def validate(events,traces,inv,frames,cache):
 loaded=[set() for _ in traces];scored=[set() for _ in traces];epochs=[-1]*len(traces);merged=[-1]*len(traces);ctrl=set();pending={};held=set();started={};completed=set();done=set();last=-1
 groups={}
 for qi,t in enumerate(traces):
  for ep,w in enumerate(t['waves']):
   for v in w['ids']:groups.setdefault((qi,ep,int(inv[v])//3),[]).append(int(v))
 for r in events:
  t=r['t'];assert t>=last;last=t;qi=r['q'];ep=r['epoch'];p=r['page'];rid=r['id'];ev=r['event'];key=(qi,ep,p)
  assert 0<=qi<len(traces)
  if ev=='epoch_known':
   assert ep==epochs[qi]+1 and merged[qi]==ep-1
   assert set(map(int,traces[qi]['waves'][ep]['parents']))<=scored[qi]
   epochs[qi]=ep
  elif ev=='control_done':assert ep==epochs[qi];ctrl.add((qi,ep))
  elif ev=='issue':
   assert ep==epochs[qi] and (qi,ep) in ctrl and rid not in pending and rid not in held
   assert p in traces[qi]['waves'][ep]['fresh'] and p not in loaded[qi]
   pending[rid]=key;held.add(rid);assert len(held)<=frames
  elif ev=='read_done':assert pending.pop(rid)==key
  elif ev=='frame_ready':
   assert rid in held and rid not in pending and p not in loaded[qi]
   loaded[qi].add(p);assert len(loaded[qi])*4096<=cache
  elif ev=='score_start':
   assert p in loaded[qi] and key not in started and key not in completed
   assert r['value']==len(groups[key]);started[key]=t
  elif ev=='score_done':
   assert key in started and t>=started.pop(key) and key not in completed
   assert r['value']==len(groups[key]) and not(set(groups[key])&scored[qi]);scored[qi].update(groups[key]);completed.add(key)
  elif ev=='frame_release':assert rid in held and key in completed;held.remove(rid)
  elif ev=='merge_start':assert all(k in completed for k in groups if k[:2]==(qi,ep))
  elif ev=='merge_done':assert ep==merged[qi]+1;merged[qi]=ep
  elif ev=='query_done':
   assert merged[qi]==len(traces[qi]['waves'])-1 and len(scored[qi])==traces[qi]['stats'][2];done.add(qi)
 assert not pending and not held and not started and len(done)==len(traces)
 return True

def main():
 out=P/'small';out.mkdir(exist_ok=False);rng=np.random.default_rng(7319);n=96;d=8;degree=8
 x=rng.integers(-5,6,(n,d)).astype('f4');g=np.array([[(i+1)%n,(i-1)%n]+list(rng.integers(n,size=degree-2)) for i in range(n)],'u4');qs=rng.integers(-5,6,(3,d)).astype('f4')
 e=Engine(x,g);ex=Exporter(x,g);bp,bi=e.pack(3);cp=rng.permutation(n).astype('u4');ci=np.argsort(cp).astype('u4');layouts={'A':(bp,bi,3),'B':(bp,bi,3),'C':(cp,ci,3)}
 np.savez(out/'fixture.npz',x=x,g=g,q=qs,bp=bp,bi=bi,cp=cp,ci=ci)
 (out/'costs.txt').write_text('S 1 1000000\nS 8192 100000000\nM 1 100000\nM 8192 10000000\nC 1 100000\nC 8192 10000000\n')
 checks=0;timings=[];negative=0;first=None
 for mode,layout in layouts.items():
  layout[1].tofile(out/f'{mode}.inv')
  paths=[];ts=[]
  for i,q in enumerate(qs):
   path=out/f'{mode}{i}.bin';a,s=ex.run(q,layout,24,4,mode!='A',path);t=read_trace(path);waves,ans=reference(x,g,q,layout,24,4,mode!='A')
   assert np.array_equal(a,ans);oa,os,_,_=e.run(q[None],layout,L=24,width=4,extra=mode!='A',threads=1);assert np.array_equal(a,oa[0]) and np.array_equal(s,os[0])
   assert len(waves)==len(t['waves'])
   for w,z in zip(waves,t['waves']):
    for key in w:assert np.array_equal(w[key],z[key]),(mode,i,key)
   paths.append(path);ts.append(t);checks+=1
  (out/f'{mode}.list').write_text(''.join(str(p)+'\n' for p in paths))
  for frames in [1,4,16]:
   for overlap in [0,1]:
    name=f'{mode}-f{frames}-o{overlap}';ledger=out/(name+'.events');result=out/(name+'.jsonl');cmd=[str(P/'replay'),str(out/f'{mode}.list'),str(out/f'{mode}.inv'),str(result),str(ledger),'2',str(frames),str(overlap),str(out/'costs.txt'),'2720000','1','4']
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=90);(out/(name+'.log')).write_text(r.stdout+r.stderr);assert r.returncode==0,(name,r.stderr)
    events=[json.loads(v) for v in ledger.read_text().splitlines()];validate(events,ts,layout[1],frames,4<<20)
    sm=json.loads(result.read_text().splitlines()[-1]);assert overlap or sm['overlap_ps']==0
    timings.append(dict(mode=mode,frames=frames,overlap=overlap,**sm))
    if mode=='B' and frames==4 and overlap:first=(events,ts,layout[1])
 assert any(r['overlap_ps']>0 for r in timings if r['overlap']==1)
 events,ts,inv=first
 for ev,field in [('score_start','t'),('frame_ready','page'),('score_done','value'),('issue','epoch'),('query_done','epoch')]:
  bad=copy.deepcopy(events);ix=next(i for i,r in enumerate(bad) if r['event']==ev)
  if ev=='score_start':bad[ix]['t']=0
  elif ev=='query_done':bad=[r for r in bad if not(r['event']=='merge_done' and r['q']==bad[ix]['q'])]
  else:bad[ix][field]+=1
  try:validate(bad,ts,inv,4,4<<20)
  except (AssertionError,KeyError,IndexError):negative+=1
  else:raise AssertionError('negative accepted '+ev)
 for event in ['frame_release','read_done','score_done']:
  bad=copy.deepcopy(events);ix=next(i for i,r in enumerate(bad) if r['event']==event);bad.pop(ix)
  try:validate(bad,ts,inv,4,4<<20)
  except (AssertionError,KeyError):negative+=1
  else:raise AssertionError('missing event accepted '+event)
 for frames,cache in [(0,4<<20),(4,0)]:
  try:validate(events,ts,inv,frames,cache)
  except AssertionError:negative+=1
  else:raise AssertionError('budget mutation accepted')
 outdata=dict(pass_=True,independent_query_traces=checks,event_runs=len(timings),rejected_mutations=negative,timings=timings,physical_calibration=False)
 (out/'validation.json').write_text(json.dumps(outdata,indent=2));print(json.dumps({k:v for k,v in outdata.items() if k!='timings'}))
if __name__=='__main__':main()
