from pathlib import Path
import ast,json,numpy as np
D=Path(__file__).resolve().parent;R=D.parent;P=R.parent
fn=next(n for n in ast.parse((D/'run.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='parse');ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'parse','exec'),ns);parse=ns['parse']
m=json.loads((P/'inputs.json').read_text());n=m['N'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));z=np.load(R/'layout_rule.npz');perm=z['perm'];inv=z['inv'];cache={};out=[]
def meta(p):
 if p in cache:return cache[p]
 vs=list(map(int,perm[p*3:p*3+3]));a,b,c=vs;na=np.unique(g[a]);na=na[na!=a];scores=np.asarray(x[na],dtype='f8')@np.asarray(x[a],dtype='f8');av=sorted((-float(score),int(v)) for v,score in zip(na,scores) if inv[v]>=p*3 and v!=a)
 if not av or av[0][1]!=b:cache[p]=None;return None
 old=av[1][1] if len(av)>1 else None
 if c==old:cache[p]=None;return None
 cand={int(g[int(g[a,i*16]),j*16]) for i in range(4) for j in range(4)};tau=float(scores.min());ip=lambda v:float(np.asarray(x[a],dtype='f8')@np.asarray(x[v],dtype='f8'));cover=set(map(int,na))|set(map(int,g[b]))|{a,b}
 def exits(v):
  ws=np.array(sorted(set(map(int,g[v]))-cover-{v}),'u4')
  if not len(ws):return []
  ss=np.asarray(x[ws],dtype='f8')@np.asarray(x[a],dtype='f8');return ws[ss>=tau].tolist()
 newex=exits(c);oldex=exits(old) if old is not None else []
 if c not in cand or ip(c)<tau or len(newex)<=len(oldex):cache[p]=None;return None
 cache[p]=dict(page=p,anchor=a,local=b,exit=c,displaced=old,newU=len(newex),oldU=len(oldex),proxy_exits=newex);return cache[p]
for case in json.loads((D/'details.json').read_text()):
 qi=case['query'];tr=parse(D/f'q{qi}_rule.trace');rows=[]
 for st,pages in tr['waves'].items():
  for p in pages:
   mm=meta(p)
   if mm is None:continue
   c=mm['exit'];sc=tr['scores'][c];exstep=tr['expand'].get(c);trigger=[v for step,v in tr['demands'][p] if step==st];offered=[];unique=[];adm=[];expanded=[]
   for w in mm['proxy_exits']:
    sources=[v for step,v in tr['needs'].get(w,[]) if step==exstep] if exstep is not None else []
    if c in sources:
     offered.append(w)
     if len(set(sources))==1:unique.append(w)
     if tr['scores'].get(w,{}).get('admitted'):adm.append(w)
     if w in tr['expand']:expanded.append(w)
   rows.append(dict(**mm,read_step=st,anchor_triggered=mm['anchor'] in trigger,triggers=trigger,extra=sc['extra'],admitted=sc['admitted'],expand_step=exstep,offered=offered,unique_source=unique,offered_admitted=adm,offered_expanded=expanded))
 sums=dict(exit_pages=len(rows),anchor_triggered=sum(r['anchor_triggered'] for r in rows),exit_extra=sum(r['extra'] for r in rows),exit_extra_admitted=sum(r['extra'] and r['admitted'] for r in rows),exit_extra_expanded=sum(r['extra'] and r['expand_step'] is not None for r in rows),exit_expanded=sum(r['expand_step'] is not None for r in rows),proxy_newU=sum(r['newU'] for r in rows),proxy_oldU=sum(r['oldU'] for r in rows),proxy_offered=sum(len(r['offered']) for r in rows),proxy_unique_source=sum(len(r['unique_source']) for r in rows),proxy_offered_admitted=sum(len(r['offered_admitted']) for r in rows),proxy_offered_expanded=sum(len(r['offered_expanded']) for r in rows))
 out.append(dict(query=qi,summary=sums,pages=rows));print(qi,sums,flush=True)
(D/'exit_usage.json').write_text(json.dumps(out,indent=2))
