from pathlib import Path
import numpy as np,json,functools,collections
D=Path(__file__).resolve().parent;P=D.parent;N=10000000
m=json.loads((P/'inputs.json').read_text());g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200));z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();dec=json.loads((D/'optimization_summary.json').read_text())['proposal_decisions']
@functools.lru_cache(maxsize=10000)
def ns(v):return set(map(int,g[v]))-{v}
def ip(a,b):return float(np.dot(x[a].astype('f8'),x[b].astype('f8')))
def side(page,old,new):
 retained=[int(v) for v in page if v!=old];arcs=[(a,b) for a,b in [retained,retained[::-1]] if b in ns(a)]
 if not arcs:return dict(retained=retained,old=old,new=new,scaffold=False,pass_=False)
 a,b=sorted(arcs,key=lambda ab:(-ip(*ab),ab[0],ab[1]))[0];threshold=min(ip(a,v) for v in ns(a));two=set(map(int,g[np.array(list(ns(a)),dtype='u4')].ravel()))|ns(a)
 def feat(c):
  n=ns(c);relevant=[w for w in n if w not in [a,b,c] and ip(a,w)>=threshold];base=ns(a)|ns(b)|{a,b,c};newcov=[w for w in relevant if w not in base];witness=sorted(u for u in ns(a) if c in ns(u));return dict(ip=ip(a,c),within2=c in two,witnesses=witness,relevant_exit_count=len(relevant),new_exit_count=len(newcov),raw_new_exit_count=len(n-base))
 before=feat(old);after=feat(new);ok=after['within2'] and after['ip']>=threshold and after['new_exit_count']>before['new_exit_count']
 return dict(retained=retained,anchor=a,local=b,old=old,new=new,scaffold=True,threshold=threshold,before=before,after=after,pass_=bool(ok))
rows=[]
for r in dec:
 if r['status'] not in ['accepted','rejected']:continue
 a,b=r['a'],r['b'];ia,ib=int(inv[a]),int(inv[b]);pa,pb=ia//3,ib//3
 sides=[side(perm[pa*3:pa*3+3],a,b),side(perm[pb*3:pb*3+3],b,a)]
 group='positive' if r['status']=='accepted' else ('answer_changed' if not r['same_answers'] else ('neutral' if r['delta_totals'][1]==0 else 'negative'))
 rows.append(dict(rank=r['rank'],nodes=[a,b],pages=[pa,pb],group=group,delta=r['delta_totals'][:3],sides=sides,pass_=all(s['pass_'] for s in sides)))
 if r['status']=='accepted':perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a]
out=dict(protocol='Fixed retained-pair scaffold; direct a->b required; deterministic smallest-id orientation for equal IP; candidate within 2 directed hops of a and IP(a,c)>=minimum IP of a outgoing neighbors; relevant exits obey same threshold; require strictly more new relevant exits than displaced node on BOTH pages. Conditional compatibility test of existing swaps, not constructing or evaluating a new layout.',groups={group:dict(n=sum(r['group']==group for r in rows),pass_count=sum(r['group']==group and r['pass_'] for r in rows),both_scaffolds=sum(r['group']==group and all(s['scaffold'] for s in r['sides']) for r in rows)) for group in ['positive','neutral','negative','answer_changed']},rows=rows)
(D/'static_rule_walkthrough.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['groups']))
