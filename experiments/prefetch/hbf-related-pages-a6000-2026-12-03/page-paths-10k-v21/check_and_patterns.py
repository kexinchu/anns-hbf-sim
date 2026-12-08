import numpy as np,json,collections
from pathlib import Path
N=10000000;P=(N+2)//3;root=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
g=np.memmap(root/'graph.u32','<u4',mode='r',shape=(N,64));inv=np.memmap(root/'inverse.u32','<u4',mode='r');order=np.memmap(root/'order.u32','<u4',mode='r');a=np.memmap('paths.bin','<u4',mode='r');pos=0;tr=[]
while pos<len(a):
 qi,nw=map(int,a[pos:pos+2]);pos+=2;ws=[]
 for r in range(nw):
  n,m=map(int,a[pos:pos+2]);pos+=2;ps=a[pos:pos+n];pos+=n;pa=a[pos:pos+m];pos+=m;ws.append((ps,pa))
 tr.append(ws)
ans={x['query']:x for x in map(json.loads,open('answers.jsonl'))};rows=[x for x in map(json.loads,open('/dev/shm/hbf-pressure-normal-first-v20-20261207/full-b1-r0-p0.jsonl')) if x['mode']==0]
for row in rows:
 hashes=[]
 for ps,pa in tr[10000+row['query']]:
  if not len(ps):continue
  h=1469598103934665603
  for v in ps:h=((h^int(v))*1099511628211)&((1<<64)-1)
  hashes.append(h)
 assert hashes==row['wave_hashes'];assert ans[10000+row['query']]['ids']==row['ids']
regression_count=len(rows)
print('REGRESSION_PASS',regression_count,flush=True)
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.memmap('queries.f32',np.float32,mode='r',shape=(10176,200))
def score(ids,q):
 xx=np.asarray(x[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=xx[:,b:b+n]*q[b:b+n]
 for o in (16,8,4,2,1):v[:,:32-o]=v[:,:32-o]+v[:,o:]
 return v[:,0]
replayed=[]
for qi in list(range(32))+list(range(5000,5032)):
 front=[];expanded=set()
 for r,(ps,pa) in enumerate(tr[qi]):
  if r:
   expected=[i for _,i in front if i not in expanded][:64];assert expected==pa.tolist(),(qi,r);expanded.update(expected)
  ix=(ps[:,None].astype(np.int64)*3+np.arange(3)).ravel();ids=np.asarray(order[ix[ix<N]]);ss=score(ids,qs[qi]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda z:(-z[0],z[1]))[:128]
 assert [i for _,i in front[:10]]==ans[qi]['ids'];assert not [i for _,i in front if i not in expanded];replayed.append(qi)
print('CPU_REPLAY_PASS',len(replayed),flush=True)
f=np.load('page_frequency.npz')['after_prefix'];src=np.argsort(-f[0],kind='stable')[:128];lookup=np.full(P,-1,np.int32);lookup[src]=np.arange(len(src))
cands=[];multip=[]
for p in src:
 ids=order[int(p)*3:min(int(p)*3+3,N)];u,c=np.unique(inv[np.asarray(g[ids]).ravel()]//3,return_counts=True);ix=np.lexsort((u,-c));cands.append(u[ix]);multip.append(c[ix])
ex=[np.zeros(len(c),np.int32) for c in cands];hit=[e.copy() for e in ex];ever=[e.copy() for e in ex];test_events=[];sourceevents=[0,0];sourcequeries=[set(),set()]
for qi,ws in enumerate(tr[:10000]):
 first=np.full(P,-1,np.int16)
 for r,(ps,pa) in enumerate(ws):first[ps]=r
 for r,(ps,pa) in enumerate(ws):
  if r<2:continue
  indices=lookup[ps];indices=indices[indices>=0]
  for si in indices:
   half=int(qi>=5000);sourceevents[half]+=1;sourcequeries[half].add(qi)
   ages=first[cands[si]];eligible=(ages<0)|(ages>r);nxt=ages==r+1;future=ages>r
   if half==0:ex[si]+=eligible;hit[si]+=nxt;ever[si]+=future
   else:test_events.append((qi,r,int(si),eligible,nxt,future))
print('PATTERN_EVENTS',sourceevents,flush=True)
ranks=[]
for si in range(len(src)):
 rate=(hit[si]+1)/(ex[si]+2);rate[ex[si]<20]=-1
 ranks.append(np.lexsort((cands[si],-multip[si],-rate)))
result={}
for name in ['graph_multiplicity','trained_next_wave']:
 stats={k:collections.Counter() for k in [1,4]};unions={k:{} for k in [1,4]}
 for qi,r,si,eligible,nxt,future in test_events:
  rank=np.arange(len(cands[si])) if name=='graph_multiplicity' else ranks[si]
  rank=rank[eligible[rank]]
  for k in [1,4]:
   pick=rank[:k];s=stats[k];s['proposed']+=len(pick);s['next_wave_hits']+=int(nxt[pick].sum());s['later_hits']+=int(future[pick].sum());s['source_events']+=1
   unions[k].setdefault((qi,r),set()).update(map(int,cands[si][pick]))
 for k in [1,4]:
  total=hits=targets=0
  for (qi,r),pred in unions[k].items():
   target=set(map(int,tr[qi][r+1][0])) if r+1<len(tr[qi]) else set();total+=len(pred);hits+=len(pred&target);targets+=len(target)
  stats[k]['dedup_proposals']=total;stats[k]['dedup_next_hits']=hits;stats[k]['next_pages_in_covered_query_waves']=targets
 result[name]={str(k):dict(v) for k,v in stats.items()}
examples=[]
for si in range(10):
 rows=[]
 for j in ranks[si][:4]:
  te=th=0
  for qi,r,s,e,n,fu in test_events:
   if s==si:te+=int(e[j]);th+=int(n[j])
  rows.append({'destination':int(cands[si][j]),'graph_edges':int(multip[si][j]),'train_eligible':int(ex[si][j]),'train_next_hits':int(hit[si][j]),'test_eligible':te,'test_next_hits':th})
 examples.append({'source':int(src[si]),'train_visits_after_prefix':int(f[0,src[si]]),'test_visits_after_prefix':int(f[1,src[si]]),'destinations':rows})
Path('patterns.json').write_text(json.dumps({'old_regression_pass':regression_count,'cpu_replay_queries':replayed,'source_selection':'top 128 train frequency pages first visited at round >=2; all graph edges of all 3 source records','source_events':sourceevents,'queries_with_sources':[len(s) for s in sourcequeries],'metrics':result,'examples':examples},indent=2))
print('ALL_PASS',flush=True)
