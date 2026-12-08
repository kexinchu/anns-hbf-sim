from pathlib import Path
import numpy as np,json,csv,functools,collections
D=Path(__file__).resolve().parent;P=D.parent;N=10000000
m=json.loads((P/'inputs.json').read_text());g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200));z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();s=json.loads((D/'optimization_summary.json').read_text())
@functools.lru_cache(maxsize=10000)
def neigh(v):return set(map(int,g[v]))-{v}
@functools.lru_cache(maxsize=2000)
def hop2(v):return set(map(int,g[np.array(list(neigh(v)),dtype='u4')].ravel()))
def pair(a,b,two=True):
 a=int(a);b=int(b);na=neigh(a);nb=neigh(b);intersection=len(na&nb);xa=x[a].astype('f8');xb=x[b].astype('f8')
 r=dict(edge=float(b in na)+float(a in nb),overlap=intersection,jaccard=intersection/max(1,len(na|nb)),cosine=float(xa@xb/(np.linalg.norm(xa)*np.linalg.norm(xb))))
 if two:r['within2']=float(b in na or b in hop2(a))+float(a in nb or a in hop2(b))
 return r
def page(v,two=True):
 ps=[pair(v[i],v[j],two) for i in range(len(v)) for j in range(i+1,len(v))]
 return {k:float(np.mean([r[k] for r in ps])) for k in ps[0]}
pr=np.load(D/'proposals.npy');proposal={}
for r in s['proposal_decisions']:
 if r['status'] in ['accepted','rejected']:proposal[(r['a'],r['b'])]=[]
for qi in range(len(pr)):
 for a,b,gap,sparse in pr[qi]:
  key=(int(a),int(b))
  if key in proposal:proposal[key].append((int(gap),int(sparse)))
rows=[]
for r in s['proposal_decisions']:
 if r['status'] not in ['accepted','rejected']:continue
 a,b=r['a'],r['b'];ia,ib=int(inv[a]),int(inv[b]);p1,p2=ia//3,ib//3;assert [p1,p2]==r['pages'];va=perm[p1*3:p1*3+3].copy();vb=perm[p2*3:p2*3+3].copy();wa=va.copy();wb=vb.copy();wa[wa==a]=b;wb[wb==b]=a
 before=[page(va),page(vb)];after=[page(wa),page(wb)];row={k:r[k] for k in ['rank','a','b','support','affected','status','same_answers']};row['group']='positive' if r['status']=='accepted' else ('answer_changed' if not r['same_answers'] else ('neutral' if r['delta_totals'][1]==0 else 'negative'))
 for k in before[0]:
  row['before_'+k]=float(np.mean([t[k] for t in before]));row['delta_'+k]=float(np.mean([t[k] for t in after]))-row['before_'+k]
 pp=proposal[(a,b)];row['gap']=np.mean([t[0] for t in pp]);row['sparse']=np.mean([t[1] for t in pp]);row['delta_pages']=r['delta_totals'][0];row['delta_waves']=r['delta_totals'][1];rows.append(row)
 if r['status']=='accepted':perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a]
with (D/'rule_features.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
features=['support','affected','gap','sparse','before_edge','delta_edge','before_overlap','delta_overlap','delta_jaccard','delta_cosine','delta_within2']
groups={}
for group in ['positive','neutral','negative','answer_changed']:
 rr=[r for r in rows if r['group']==group];groups[group]=dict(n=len(rr),features={k:dict(mean=float(np.mean([r[k] for r in rr])),median=float(np.median([r[k] for r in rr]))) for k in features} if rr else {})
rules={}
for k in ['delta_edge','delta_overlap','delta_cosine','delta_within2','sparse']:
 rules[k]={}
 for sign,fn in [('negative',lambda v:v < -1e-9),('zero',lambda v:abs(v)<=1e-9),('positive',lambda v:v>1e-9)]:
  rr=[r for r in rows if fn(r[k])];rules[k][sign]=dict(n=len(rr),groups=dict(collections.Counter(r['group'] for r in rr)))
samples={};rng=np.random.default_rng(20261204);pids=rng.choice(N//3,5000,replace=False)
for name in ['graph_bnp','train_paths']:
 pp=np.load(P/('layout_'+name+'.npz'))['perm'];vals=[page(pp[int(p)*3:int(p)*3+3],False) for p in pids];samples[name]={k:float(np.mean([v[k] for v in vals])) for k in vals[0]};neigh.cache_clear()
out=dict(groups=groups,rule_bins=rules,page_sample=dict(n=5000,seed=20261204,means=samples),scope='Existing selected proposals only; observational feature association, not a rule intervention or unseen validation. Features average all three unordered pairs in each of the two pages. edge and within2 count both directed orientations (0..2).')
(D/'rule_analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
