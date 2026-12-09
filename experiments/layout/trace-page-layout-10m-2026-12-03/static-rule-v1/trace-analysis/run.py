import sys,json,ctypes as C,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;P=R.parent;sys.path.insert(0,str(P));from runner import Engine
m=json.loads((P/'inputs.json').read_text());n=m['N'];dim=m['D'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,dim))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g);q=np.ascontiguousarray(np.load(R/'eval_queries.npy')[2048:]);gt=np.load(R/'eval_gt.npz')['ids'][2048:];source=np.load(R/'eval_source_rows.npy')[2048:]
trace=C.CDLL(str(D/'engine_trace.so'));trace.search.argtypes=e.lib.search.argtypes+[C.c_char_p,C.c_int64];profile=C.CDLL(str(D/'engine_profile.so'));profile.profile.argtypes=e.lib.search.argtypes
layouts={name:(lambda z:(z['perm'],z['inv'],3))(np.load(R/f'layout_{name}.npz')) for name in ['local','rule']};saved={name:np.load(R/f'eval_test_{name}_L96.npz') for name in layouts}
rows=[]
for name,(p,i,cap) in layouts.items():
 a=np.empty((len(q),10),'u4');s=np.zeros((len(q),11),'f8');t=time.monotonic();profile.profile(x.ctypes.data,g.ctypes.data,n,dim,64,q.ctypes.data,len(q),p.ctypes.data,i.ctypes.data,3,96,16,1,a.ctypes.data,s.ctypes.data,None,0,8)
 assert np.array_equal(a,saved[name]['answers']) and np.array_equal(s[:,:6],saved[name]['stats']);np.savez(D/f'profile_{name}.npz',stats=s);rows.append(dict(layout=name,means=s.mean(0).tolist(),seconds=time.monotonic()-t))
(D/'profile.json').write_text(json.dumps(dict(rows=rows,queries=4096,columns=['pages','rounds','scored','extras','expanded','cache_bytes','extra_admitted','extra_expanded','extra_expansion_lag_sum','extra_finaltop10','extra_finaltopL'],exact_archive_match=True),indent=2))
def run(qi,name,path=None,skip=-1):
 p,i,cap=layouts[name];qq=np.ascontiguousarray(q[qi:qi+1]);a=np.empty((1,10),'u4');s=np.zeros((1,6),'f8');trace.search(x.ctypes.data,g.ctypes.data,n,dim,64,qq.ctypes.data,1,p.ctypes.data,i.ctypes.data,3,96,16,1,a.ctypes.data,s.ctypes.data,None,0,1,None if path is None else str(path).encode(),skip);return a[0],s[0]
def parse(path):
 out=dict(scores={},expand={},waves={},parents={},needs={},demands={})
 for line in path.read_text().splitlines():
  z=line.split();tag=z[0]
  if tag=='S':
   st,r,v,p,extra,admit=map(int,z[1:7]);out['scores'][v]=dict(step=st,round=r,page=p,extra=extra,admitted=admit,ip=float(z[7]))
  elif tag=='E':
   st,r,v=map(int,z[1:]);out['expand'][v]=st;out['parents'].setdefault(st,[]).append(v)
  elif tag=='F':
   st,r,p=map(int,z[1:]);out['waves'].setdefault(st,[]).append(p)
  elif tag=='N':
   st,v,w=map(int,z[1:]);out['needs'].setdefault(w,[]).append([st,v])
  elif tag=='D':
   st,v,p=map(int,z[1:]);out['demands'].setdefault(p,[]).append([st,v])
 return out
out=[]
for qi in [1879,1074,3345,905,3263]:
 case=dict(query=qi,source_row=int(source[qi]),runs={});data={}
 for name in layouts:
  path=D/f'q{qi}_{name}.trace';a,s=run(qi,name,path);assert np.array_equal(a,saved[name]['answers'][qi]) and np.array_equal(s,saved[name]['stats'][qi]);tr=parse(path);data[name]=tr
  extra=[v for v,t in tr['scores'].items() if t['extra']];case['runs'][name]=dict(answers=a.tolist(),stats=s.tolist(),recall=len(set(a)&set(gt[qi]))/10,extra_admitted=sum(tr['scores'][v]['admitted'] for v in extra),extra_expanded=sum(v in tr['expand'] for v in extra),waves=[dict(step=k,pages=len(tr['waves'].get(k,[])),parents=tr['parents'].get(k,[]),extra_parents=[v for v in tr['parents'].get(k,[]) if tr['scores'][v]['extra']],gt_seen=sum(tr['scores'].get(int(v),{}).get('step',999)<=k for v in gt[qi])) for k in sorted(set(tr['waves'])|set(tr['parents']))])
 tr=data['rule'];baseline=data['local'];a0=np.array(case['runs']['rule']['answers']);s0=np.array(case['runs']['rule']['stats']);inter=[]
 for v,t in tr['scores'].items():
  if not(t['extra'] and t['admitted']):continue
  a,s=run(qi,'rule',skip=v);p=t['page'];members=layouts['rule'][0][p*3:p*3+3];inter.append(dict(node=v,score_step=t['step'],expand_step=tr['expand'].get(v),local_score_step=baseline['scores'].get(v,{}).get('step'),local_expand_step=baseline['expand'].get(v),page=p,members=members.tolist(),triggers=[z for z in tr['demands'].get(p,[]) if z[0]==t['step']],without_stats=s.tolist(),round_delta=float(s[1]-s0[1]),page_delta=float(s[0]-s0[0]),same_answers=bool(np.array_equal(a,a0)),recall=len(set(a)&set(gt[qi]))/10))
 case['interventions']=inter
 valid=[r for r in inter if r['same_answers']];chosen=[]
 if valid:
  chosen=[max(valid,key=lambda r:(r['round_delta'],r['page_delta'])),min(valid,key=lambda r:(r['round_delta'],r['page_delta']))]
 for row in {r['node']:r for r in chosen}.values():run(qi,'rule',D/f'q{qi}_skip{row["node"]}.trace',row['node'])
 out.append(case);(D/'details.json').write_text(json.dumps(out,indent=2));print('CASE',qi,'interventions',len(inter),flush=True)
(D/'checks.json').write_text(json.dumps(dict(all4096_profile_archive_match=True,all10_detailed_runs_archive_match=True,layouts_unchanged=True,layout_sha256={n:__import__('hashlib').sha256((R/f'layout_{n}.npz').read_bytes()).hexdigest() for n in layouts}),indent=2))
