import sys,ctypes as C,json,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent;sys.path.insert(0,str(P));from runner import Engine
m=json.loads((P/'inputs.json').read_text());n=m['N'];d=m['D'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g)
lib=C.CDLL(str(D/'engine_trace.so'));lib.search.argtypes=e.lib.search.argtypes+[C.c_char_p,C.c_int64]
qs=np.load(P/'followup/queries.npy')[4096:];gt=np.load(P/'followup/gt.npz')['ids'][4096:];source=np.load(P/'followup/source_rows.npy')[4096:]
layouts={}
for name in ['graph_bnp','train_paths']:
 z=np.load(P/f'layout_{name}.npz');layouts[name]=(z['perm'],z['inv'],3)
def run(qi,name,L,width,logfile=None,skip=-1):
 q=np.ascontiguousarray(qs[qi:qi+1]);p,i,cap=layouts[name];a=np.empty((1,10),'u4');s=np.zeros((1,6),'f8')
 lib.search(x.ctypes.data,g.ctypes.data,n,d,64,q.ctypes.data,1,p.ctypes.data,i.ctypes.data,cap,L,width,1,a.ctypes.data,s.ctypes.data,None,0,1,None if logfile is None else str(logfile).encode(),skip)
 return a[0],s[0]
def parse(path):
 scores={};expand={};waves={};parents={};needs={};demands={}
 for line in path.read_text().splitlines():
  z=line.split();tag=z[0]
  if tag=='S':
   st,r,v,p,extra,admit=map(int,z[1:7]);scores[v]=dict(step=st,round=r,page=p,extra=extra,admitted=admit,ip=float(z[7]))
  elif tag=='E':
   st,r,v=map(int,z[1:]);expand[v]=st;parents.setdefault(st,[]).append(v)
  elif tag=='F':
   st,r,p=map(int,z[1:]);waves.setdefault(st,[]).append(p)
  elif tag=='N':
   st,v,w=map(int,z[1:]);needs.setdefault(w,[]).append([st,v])
  elif tag=='D':
   st,v,p=map(int,z[1:]);demands.setdefault(p,[]).append([st,v])
 return dict(scores=scores,expand=expand,waves=waves,parents=parents,needs=needs,demands=demands)
allout=[]
for qi in [3376,3,1336]:
 for L,width in [(128,4),(80,4),(80,16)]:
  parsed={};out=dict(qi=qi,source_row=int(source[qi]),L=L,width=width,runs={})
  for name in layouts:
   tag=f'q{qi}_{name}_L{L}_w{width}';path=D/(tag+'.trace');a,s=run(qi,name,L,width,path)
   # Exact original-controller equivalence, not only recall.
   aa,ss,_,_=e.run(qs[qi:qi+1],layouts[name],L=L,width=width,threads=1)
   assert np.array_equal(a,aa[0]) and np.array_equal(s,ss[0]),tag
   stored=P/'followup'/f'test_{name}{"_w16" if width==16 else ""}_L{L}.npz'
   z=np.load(stored);assert np.array_equal(a,z['answers'][qi]) and np.array_equal(s,z['stats'][qi]),tag
   data=parse(path);parsed[name]=data
   extras=[v for v,z in data['scores'].items() if z['extra']]
   out['runs'][name]=dict(answers=a.tolist(),stats=s.tolist(),recall=len(set(a)&set(gt[qi]))/10,extras_expanded=sum(v in data['expand'] for v in extras),extras_in_final=sum(v in a for v in extras),extras_admitted=sum(data['scores'][v]['admitted'] for v in extras),waves=[dict(step=st,pages=len(data['waves'].get(st,[])),parents=data['parents'].get(st,[]),extra_expanded=[v for v in data['parents'].get(st,[]) if data['scores'][v]['extra']],best_gt_seen=sum(data['scores'].get(int(v),{}).get('step',999)<=st for v in gt[qi])) for st in sorted(set(data['waves'])|set(data['parents']))])
  # Intervene on every learned-layout extra that eventually gets expanded.
  tr=parsed['train_paths'];ba=parsed['graph_bnp'];a0=np.array(out['runs']['train_paths']['answers']);s0=np.array(out['runs']['train_paths']['stats']);interventions=[]
  for v in tr['expand']:
   if not tr['scores'][v]['extra']:continue
   a,s=run(qi,'train_paths',L,width,skip=v)
   page=tr['scores'][v]['page'];step=tr['scores'][v]['step'];perm,inv,_=layouts['train_paths']
   interventions.append(dict(node=v,score_step=step,expand_step=tr['expand'][v],baseline_score_step=ba['scores'].get(v,{}).get('step'),baseline_expand_step=ba['expand'].get(v),page=page,mates=perm[page*3:page*3+3].tolist(),page_triggers=[z for z in tr['demands'].get(page,[]) if z[0]==step],trigger_edges={str(w):[z for z in tr['needs'].get(w,[]) if z[0]==step] for st,w in tr['demands'].get(page,[]) if st==step},without_extra_stats=s.tolist(),round_delta=float(s[1]-s0[1]),page_delta=float(s[0]-s0[0]),same_answers=bool(np.array_equal(a,a0)),recall=len(set(a)&set(gt[qi]))/10))
  a,s=run(qi,'train_paths',L,width,skip=-2);out['all_extra_off']=dict(stats=s.tolist(),recall=len(set(a)&set(gt[qi]))/10)
  out['interventions']=interventions;allout.append(out)
  (D/'details.json').write_text(json.dumps(allout,indent=2));print('DONE',qi,L,width,'interventions',len(interventions),flush=True)
(D/'checks.json').write_text(json.dumps(dict(controller_and_archived_output_exact_match=True,runs=18,selection='posthoc maximum gain,first zero-round-difference,maximum loss among same per-query recall>=.9 at width16,L80; illustrative,not representative'),indent=2))
