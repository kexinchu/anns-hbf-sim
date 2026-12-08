import sys,json,ctypes as C
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent;sys.path.insert(0,str(P));from runner import Engine
m=json.loads((P/'inputs.json').read_text());n=m['N'];d=m['D'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g)
lib=C.CDLL(str(D/'engine_capped.so'));lib.search.argtypes=e.lib.search.argtypes+[C.c_char_p,C.c_int64,C.c_int]
q=np.load(P/'followup/queries.npy')[4096:];gt=np.load(P/'followup/gt.npz')['ids'][4096:]
z=np.load(P/'layout_train_paths.npz');layouts={'base':(z['perm'],z['inv'],3)};specs={'A':(3376,3456861,1160665,3),'B':(1336,2787543,5385228,4)};meta={}
for tag,(qi,a,b,t0) in specs.items():
 p=layouts['base'][0].copy();i=layouts['base'][1].copy();ia=int(i[a]);ib=int(i[b]);pages=[ia//3,ib//3]
 old=[p[v*3:v*3+3].tolist() for v in pages];p[ia],p[ib]=p[ib],p[ia];i[a],i[b]=i[b],i[a]
 assert np.array_equal(i[p],np.arange(n,dtype='u4'))
 meta[tag]=dict(query=qi,swap=[a,b],pages=pages,before=old,after=[p[v*3:v*3+3].tolist() for v in pages],t0=t0)
 layouts[tag]=(p,i,3)
def run(qi,tag,cap,path):
 p,i,_=layouts[tag];qq=np.ascontiguousarray(q[qi:qi+1]);a=np.empty((1,10),'u4');s=np.zeros((1,6),'f8')
 lib.search(x.ctypes.data,g.ctypes.data,n,d,64,qq.ctypes.data,1,p.ctypes.data,i.ctypes.data,3,80,16,1,a.ctypes.data,s.ctypes.data,None,0,1,str(path).encode(),-1,cap)
 return a[0],s[0]
def parse(path,qi):
 steps={};scored={};expanded={};lines=path.read_text().splitlines();capped=False
 for line in lines:
  z=line.split();t=int(z[1]);st=steps.setdefault(t,dict(step=t,parents=[],pages=0,scored=0))
  if z[0]=='S':scored[int(z[3])]=dict(step=t,extra=int(z[5]),admitted=int(z[6]),ip=float(z[7]));st['scored']+=1
  elif z[0]=='E':st['parents'].append(int(z[3]));expanded[int(z[3])]=t
  elif z[0]=='F':st['pages']+=1
  elif z[0]=='C':capped=True
 for t,st in steps.items():st['gt_seen']=sum(scored.get(int(v),{}).get('step',999)<=t for v in gt[qi])
 return dict(steps=list(steps.values()),scored=scored,expanded=expanded,capped=capped)
rows=[]
for tag,(qi,_,_,t0) in specs.items():
 pair={}
 for name in ['base',tag]:
  fullpath=D/f'q{qi}_{name}_full.trace';a,s=run(qi,name,-1,fullpath);aa,ss,_,_=e.run(q[qi:qi+1],layouts[name],L=80,width=16,threads=1);assert np.array_equal(a,aa[0]) and np.array_equal(s,ss[0])
  if name=='base':
   old=np.load(P/'followup/test_train_paths_w16_L80.npz');assert np.array_equal(a,old['answers'][qi]);assert np.array_equal(s,old['stats'][qi])
  full=parse(fullpath,qi);shortpath=D/f'q{qi}_{name}_short.trace';a1,s1=run(qi,name,t0+3,shortpath);short=parse(shortpath,qi)
  shortlines=[l for l in shortpath.read_text().splitlines() if not l.startswith('C ')];fulllines=fullpath.read_text().splitlines();assert fulllines[:len(shortlines)]==shortlines
  deficit=sum((16-len(st['parents']))/16 for st in short['steps'] if t0<st['step']<=t0+3)
  watched={str(v):dict(score=full['scored'].get(v),expand=full['expanded'].get(v)) for v in [2027250,3456861,1160665,2787543,5385228,7289085,6447747]}
  pair[name]=dict(answers=a.tolist(),stats=s.tolist(),recall=len(set(a)&set(gt[qi]))/10,full_steps=full['steps'],local=dict(stats=s1.tolist(),capped=short['capped'],deficit=deficit,steps=short['steps']),watched=watched)
 base=pair['base'];new=pair[tag];bs=np.array(base['stats']);ns=np.array(new['stats']);same=base['answers']==new['answers'];budget=bool(ns[0]<=1.05*bs[0] and ns[2]<=1.05*bs[2]);gain=float((bs[1]-ns[1])/bs[1])
 out=dict(tag=tag,metadata=meta[tag],runs=pair,local_deficit_gain=base['local']['deficit']-new['local']['deficit'],same_ordered_answers=same,budget_pass=budget,full_wave_gain=gain,accepted=bool(same and budget and gain>0),delta_stats=(ns-bs).tolist());rows.append(out);print(json.dumps({k:v for k,v in out.items() if k!='runs'}),flush=True)
# Both cases plus random collateral queries; same fixed L and width, not quality matching.
rng=np.random.default_rng(20261207);pool=np.setdiff1d(np.arange(4096),[3376,1336]);ids=np.r_[[3376,1336],np.sort(rng.choice(pool,64,replace=False))];res={}
for tag,layout in layouts.items():
 a,s,_,elapsed=e.run(q[ids],layout,L=80,width=16,threads=2);np.savez(D/f'audit_{tag}.npz',ids=ids,answers=a,stats=s);r=np.array([len(set(v)&set(w))/10 for v,w in zip(a,gt[ids])]);res[tag]=dict(stats_mean=s[2:].mean(0).tolist(),recall_mean=float(r[2:].mean()),target_stats=s[:2].tolist(),target_recall=r[:2].tolist(),seconds=elapsed)
 for tt,(qi,aa,bb,t0) in specs.items():
  if tag==tt:
   p=layout[0].copy();i=layout[1].copy();ia=int(i[aa]);ib=int(i[bb]);p[ia],p[ib]=p[ib],p[ia];i[aa],i[bb]=i[bb],i[aa];assert np.array_equal(p,layouts['base'][0]);assert np.array_equal(i,layouts['base'][1])
(D/'results.json').write_text(json.dumps(dict(cases=rows,collateral=res,checks=dict(uncapped_matches_original=True,base_matches_archive=True,short_matches_full_prefix=True,swap_inverse_and_reversal=True),scope='posthoc two-swap mechanism study; no generalization or GPU/HBF throughput claim'),indent=2))
