import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,joblib,collections,struct
from pathlib import Path
out=Path(__file__).resolve().parent;src=Path('/dev/shm/hbf-fused-top8-v23-20261207');root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');N=10000000
inv=np.memmap(root/'inverse.u32','<u4',mode='r');order=np.memmap(root/'order.u32','<u4',mode='r');graph=np.memmap(root/'graph.u32','<u4',mode='r',shape=(N,64));x=np.memmap('/dev/shm/hbf_gemm25m_base.f32','<f4',mode='r',shape=(25000000,200));qs=np.memmap('/dev/shm/hbf-page-paths-10k-v21-20261207/queries.f32','<f4',mode='r',shape=(10176,200));bundle=joblib.load('/dev/shm/hbf-node-frontier-v22-20261207/models.joblib')['plus_partial_rank'];ix=bundle['features'];tree=bundle['model'];threshold=bundle['threshold']
def score(ids,q):
 a=np.asarray(x[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=a[:,b:b+n]*q[b:b+n]
 for k in (16,8,4,2,1):v[:,:32-k]=v[:,:32-k]+v[:,k:]
 return v[:,0]
summary={}
for B in [1,8]:
 waves=collections.defaultdict(list);records={r['query']:r for r in map(json.loads,open(src/f'full-b{B}-r0.jsonl')) if r['mode']==0}
 for r in map(json.loads,open(src/f'full-b{B}-r0-waves.jsonl')):
  if r['mode']==0 and r['event']=='control':waves[r['query']].append(r)
 batches=collections.defaultdict(lambda:collections.defaultdict(list))
 for q0 in range(5000,5032,B):
  for e in map(json.loads,open(src/f'full-b{B}-r0-ledger-b{B}-q{q0}-m0.jsonl')):
   if e['event']=='score_done':batches[q0+e['slot']][e['t_ps']].append(e['page'])
 checkpoints=[];stats=collections.Counter()
 for qi in range(5000,5032):
  front=[];expanded=set();visible=set();pagewave={p:j for j,w in enumerate(waves[qi]) for p in w['pages']};groups=collections.defaultdict(list)
  for t,ps in sorted(batches[qi].items()):
   r=pagewave[ps[0]];assert all(pagewave[p]==r for p in ps);groups[r].append((t,ps))
  nonempty=0
  for r,w in enumerate(waves[qi]):
   chosen=[i for s,i in front if i not in expanded][:64] if r else []
   if r:
    expected=set(map(int,(inv[np.asarray(graph[chosen]).ravel()]//3)))-visible if chosen else set();assert expected==set(w['pages']);expanded.update(chosen)
   visible.update(w['pages']);old=front.copy();old10=old[9][0] if len(old)>=10 else 0;old64=old[63][0] if len(old)>=64 else 0;oldun=sum(i not in expanded for s,i in old);prefix=set();wave_nodes=set();predicted=[];eligible_early=[];cp_this=[]
   if w['pages']:nonempty+=1
   for bi,(t,ps) in enumerate(groups[r]):
    loc=(np.asarray(ps,np.int64)[:,None]*3+np.arange(3)).ravel();ids=np.asarray(order[loc[loc<N]]);ss=score(ids,qs[qi]);fresh=sorted(zip(map(float,ss),map(int,ids)),key=lambda z:(-z[0],z[1]));freshset=set(map(int,ids));wave_nodes.update(freshset);batchrank={i:j+1 for j,(s,i) in enumerate(fresh)};prefix.update(ps);remaining=len(w['pages'])-len(prefix);front=sorted(front+fresh,key=lambda z:(-z[0],z[1]))[:256]
    if r<2 or not remaining:continue
    pgmax={}
    for s,i in fresh:pg=int(inv[i]//3);pgmax[pg]=max(pgmax.get(pg,-float('inf')),s)
    rows=[];nodes=[]
    for rank,(s,i) in enumerate([v for v in front if v[1] not in expanded][:64],1):
     if i not in freshset:continue
     pg=int(inv[i]//3);nodes.append(i);rows.append([qi,r,bi,i,0,0,1,rank,s,s-old10,s-old64,1+sum((-v,j)<(-s,i) for v,j in old),len(prefix)/len(w['pages']),remaining,0,0,0,0,s-pgmax[pg],sum(int(inv[j]//3)==pg for v,j in front),batchrank[i],oldun,(len(w['pages'])+1023)//1024])
    if not rows:continue
    probabilities=tree.predict_proba(np.asarray(rows,np.float32)[:,ix])[:,1];selected=[i for i,prob in zip(nodes,probabilities) if prob>=threshold];eligible_early.extend(nodes)
    dest=[];used=set();actionnodes=[]
    for i in selected:
     if any(int(inv[v]//3) not in visible for v in graph[i]):actionnodes.append(i)
    for j in range(64):
     for i in actionnodes:
      p=int(inv[int(graph[i,j])]//3)
      if p not in visible and p not in used:used.add(p);dest.append(p)
    predicted.extend(actionnodes)
    if dest:
     cp={'query':qi,'wave':nonempty,'logical_round':r,'batch':bi,'baseline_ready_ps':t,'prerequisites':sorted(prefix),'pages':dest,'sources':actionnodes};checkpoints.append(cp);cp_this.append(cp)
   assert prefix==set(w['pages'])
   if r>=2:
    nxt=set(i for s,i in front if i not in expanded);nxt=set([i for s,i in front if i not in expanded][:64]);truth=nxt&wave_nodes
    stats['fresh_next_nodes']+=len(truth);stats['early_eligible_nodes']+=len(eligible_early);stats['selected_nodes']+=len(predicted);stats['true_selected_nodes']+=len(set(predicted)&truth)
    nextpages=set(map(int,inv[np.asarray(graph[list(nxt)]).ravel()]//3))-visible if nxt else set()
    for c in cp_this:stats['predicted_pages_before_cross_packet_dedup']+=len(c['pages']);stats['true_next_pages_before_cross_packet_dedup']+=len(set(c['pages'])&nextpages)
  assert [i for s,i in front[:10]]==records[qi]['ids'];stats['validated_queries']+=1
 with open(out/f'checkpoints-b{B}.bin','wb') as f:
  f.write(struct.pack('<I',len(checkpoints)))
  for c in checkpoints:
   f.write(struct.pack('<IIII',c['query'],c['wave'],len(c['prerequisites']),len(c['pages'])));f.write(np.asarray(c['prerequisites'],dtype='<u4').tobytes());f.write(np.asarray(c['pages'],dtype='<u4').tobytes())
 (out/f'checkpoints-b{B}.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in checkpoints));stats['checkpoints']=len(checkpoints);stats['precision']=stats['true_selected_nodes']/stats['selected_nodes'];stats['coverage']=stats['true_selected_nodes']/stats['fresh_next_nodes'];summary[str(B)]=dict(stats);print('EXPORTED',B,summary[str(B)],flush=True)
(out/'checkpoint_validation.json').write_text(json.dumps(summary,indent=2))
