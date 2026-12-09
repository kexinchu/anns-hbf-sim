import numpy as np,json
from pathlib import Path
N=10000000;root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');order=np.memmap(root/'order.u32',np.uint32,mode='r');inv=np.memmap(root/'inverse.u32',np.uint32,mode='r');g=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64));x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));q=np.fromfile('queries.f32',np.float32).reshape(-1,200);gt=np.fromfile('gt.u32',np.uint32).reshape(64,10)
def score(ids,query):
 xx=np.asarray(x[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=xx[:,b:b+n]*query[b:b+n]
 for o in (16,8,4,2,1):v[:,:32-o]=v[:,:32-o]+v[:,o:]
 return v[:,0]
rows=[]
for qi in range(5000,5064):
 front=[];seen=set();expanded=set();ps=sorted(set(map(int,inv[np.array([0,N//4,N//2,3*N//4])]//3)));waves=[]
 while True:
  seen.update(ps);ix=(np.asarray(ps,np.int64)[:,None]*3+np.arange(3)).ravel();ids=order[ix[ix<N]];ss=score(ids,q[qi]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda v:(-v[0],v[1]))[:256];waves.append(ps)
  chosen=[i for s,i in front if i not in expanded][:64]
  if not chosen:break
  expanded.update(chosen);ps=sorted(set(map(int,inv[np.asarray(g[chosen]).ravel()]//3))-seen)
 result=[i for s,i in front[:10]];rows.append({'query':qi,'ids':result,'recall':len(set(result)&set(gt[qi-5000]))/10,'pages':len(seen),'nonempty_waves':sum(bool(w) for w in waves)})
 print('Q',qi,rows[-1]['recall'],flush=True)
Path('quality-beam256.json').write_text(json.dumps(rows,indent=2));print('FORMAL',np.mean([r['recall'] for r in rows[:32]]),'SMOKE',np.mean([r['recall'] for r in rows[32:]]),flush=True)
# Preserve the original unqualified point, rather than silently discard it.
old={r['query']:r for r in map(json.loads,open('/dev/shm/hbf-page-paths-10k-v21-20261207/answers.jsonl'))}
Path('quality-beam128.json').write_text(json.dumps([{'query':qi,'recall':len(set(old[qi]['ids'])&set(gt[qi-5000]))/10} for qi in range(5000,5064)],indent=2))
