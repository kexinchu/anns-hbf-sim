"""Independent Python transition audit + FP64 payload check on first8 per mode."""
import json,heapq,bisect,sys,hashlib
import numpy as np
from trace_io import P,read_trace

def main():
 m=json.loads((P.parent/'inputs.json').read_text());n=m['N'];d=m['D'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));sel=json.loads((P/'data/selection.json').read_text())['selected'];queries=np.load(P.parent/'followup/queries.npy')[4096:];qids=np.load(P/'data/sample_qids.npy');checks=[]
 if (P/'data/curves.json').exists():sel.update({r['tag']:r for r in json.loads((P/'data/curves.json').read_text())})
 for tag,spec in sel.items():
  z=np.load(P.parent/f"layout_{spec['layout']}.npz");perm,inv=z['perm'],z['inv']
  for j in range(8):
   t=read_trace(P/'data'/tag/f'{j:04}.bin');q=queries[qids[j]];L=t['L'];best=[];front=[];seen=set();expanded=set();loaded=set()
   for ep,w in enumerate(t['waves']):
    if ep==0:parents=[];required=[k*n//4 for k in range(4)]
    else:
     parents=[]
     while len(parents)<t['width'] and front:
      if len(best)==L and front[0]>best[-1]:front.clear();break
      _,v=heapq.heappop(front)
      if v not in expanded:expanded.add(v);parents.append(v)
     assert parents
     required=sorted({int(v) for p in parents for v in g[p] if v not in seen})
    assert np.array_equal(parents,w['parents']) and np.array_equal(required,w['required'])
    fresh=[]
    for v in required:
     p=int(inv[v])//3
     if p not in loaded:fresh.append(p);loaded.add(p)
    if t['extra']:fresh.sort()
    assert np.array_equal(fresh,w['fresh'])
    expected=[v for v in required if v not in seen];added=set(expected);demanded=len(expected)
    if t['extra']:
     for p in fresh:
      for v in perm[p*3:min(n,(p+1)*3)]:
       v=int(v)
       if v not in seen and v not in added:expected.append(v);added.add(v)
    assert np.array_equal(expected,w['ids']) and demanded==w['demand']
    rows=x[w['ids']].astype('f8');qr=q.astype('f8');ref=rows@qr;bound=np.abs(rows*qr).sum(1)*2e-5+1e-7
    assert (np.abs(ref-w['scores'])<=bound).all()
    for v,score in zip(expected,w['scores']):
     seen.add(v);p=(-float(score),v)
     if len(best)<L or p<best[-1]:bisect.insort(best,p);del best[L:];heapq.heappush(front,p)
   # No undiscovered expandable candidate remains after the recorded final wave.
   while front:
    p=heapq.heappop(front)
    if len(best)==L and p>best[-1]:break
    assert p[1] in expanded
   assert [v for _,v in best[:10]]==list(t['answers'])
   assert len(seen)==t['stats'][2] and len(loaded)==t['stats'][0]
   checks.append(dict(tag=tag,query=int(qids[j]),waves=len(t['waves']),scored=len(seen),pages=len(loaded)))
 (P/'data/independent_audit.json').write_text(json.dumps(dict(pass_=True,checks=checks,method='independent Python candidate transitions, physical-page mapping, exact required/extra membership, FP64 IP error bounds on every scored vector',scope='8 per variant;all256 exported answers/counters also compared to old engine'),indent=2));print('PASS',len(checks),'real10M query traces')
if __name__=='__main__':main()
