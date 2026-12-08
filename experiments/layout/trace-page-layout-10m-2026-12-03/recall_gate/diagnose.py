from engine_setup import *
old=json.loads(Path('/dev/shm/kec23008_cap_ablation_20261203/reserved_summary.json').read_text());cases=[r for r in old['decisions'] if r['phase']=='reserved'];out=[];T=time.monotonic();replays=0
for case in cases:
 a,b=case['a'],case['b'];p1,p2=int(inv[a]//3),int(inv[b]//3);ids=np.union1d(post[int(po[p1]):int(po[p1+1])],post[int(po[p2]):int(po[p2+1])]);swap(a,b);answers=[];stats=[]
 for lo in range(0,len(ids),128):
  aa,ss,_,_=collect(q[ids[lo:lo+128]]);answers.append(aa);stats.append(ss)
 ans=np.concatenate(answers);st=np.concatenate(stats);swap(a,b);dh,changes=gt.delta(ids,baseans[ids],ans);delta=st-basest[ids];assert np.array_equal(delta.sum(0),case['delta']);replays+=len(ids)
 for r in changes:
  j=int(np.searchsorted(ids,r['query']));r['delta_pages']=float(delta[j,0]);r['delta_rounds']=float(delta[j,1])
 row=dict(rank=case['rank'],a=a,b=b,support=case['support'],affected=len(ids),changed_ordered=int(np.any(ans!=baseans[ids],axis=1).sum()),changed_sets=len(changes),improved_queries=int((dh>0).sum()),worsened_queries=int((dh<0).sum()),delta_hits=int(dh.sum()),max_loss_hits=int(-dh.min()),delta_rounds=float(delta[:,1].sum()),delta_pages=float(delta[:,0].sum()),changes=changes)
 np.savez(D/f'diagnostic_rank{case["rank"]}.npz',query_ids=ids,answers=ans,stats=st,delta_hits=dh);out.append(row);print(json.dumps(row),flush=True)
(D/'diagnosis.json').write_text(json.dumps(dict(candidates=out,full_replays=replays,seconds=time.monotonic()-T,exact_gt_queries=len(gt.cache),gt_seconds=gt.seconds,gt_build_seconds=gt.build_seconds),indent=2))
