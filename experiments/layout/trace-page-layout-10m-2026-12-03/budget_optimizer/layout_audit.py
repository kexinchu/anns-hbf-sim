from pathlib import Path
import numpy as np,json,csv
D=Path(__file__).resolve().parent;P=D.parent;N=10000000
out={}
for old,new,name in [(P/'layout_graph_bnp.npz',P/'layout_train_paths.npz','graph_to_coocc'),(P/'layout_train_paths.npz',D/'layout_optimized.npz','coocc_to_optimized')]:
 a=np.load(old);b=np.load(new);ap=a['perm'];ai=a['inv'];bp=b['perm'];bi=b['inv'];hist=np.zeros(3,dtype='i8');samegroup=0
 for lo in range(0,N,200000):
  v=np.arange(lo,min(N,lo+200000));oldp=ai[v]//3;newp=bi[v]//3;kept=np.zeros(len(v),dtype='i8')
  for j in range(3):
   pos=oldp*3+j;valid=pos<N;peer=ap[np.minimum(pos,N-1)];kept+=valid&(peer!=v)&(bi[peer]//3==newp)
  hist+=np.bincount(kept,minlength=3)
 ag=np.sort(ap[:N//3*3].reshape(-1,3),axis=1);bg=np.sort(bp[:N//3*3].reshape(-1,3),axis=1)
 out[name]=dict(nodes_changed_page_id=int(np.sum(ai//3!=bi//3)),nodes_changed_position=int(np.sum(ai!=bi)),nodes_retaining_0_1_2_old_peers=hist.tolist(),same_id_full_page_members_changed=int(np.any(ag!=bg,axis=1).sum()),total_pages=(N+2)//3)
 if name=='coocc_to_optimized':
  s=json.loads((D/'optimization_summary.json').read_text());rows=[]
  for i,r in enumerate(s['accepted']):
   p1,p2=r['pages'];delta=r['delta_totals'];row=dict(swap=i+1,node_a=r['a'],node_b=r['b'],page_a=p1,page_b=p2,support=r['support'],affected_queries=r['affected'],affected_training_pct=r['affected']/1000,changed_stats_queries=r['changed_stats_queries'],changed_within_affected_pct=100*r['changed_stats_queries']/r['affected'],delta_pages=delta[0],delta_waves=delta[1],delta_scored=delta[2],wave_savings_share_pct=-delta[1]/247*100,page_savings_share_pct=-delta[0]/88387*100)
   for tag,p in [('a',p1),('b',p2)]:
    row['page_'+tag+'_before']=' '.join(map(str,ap[p*3:min(N,p*3+3)]));row['page_'+tag+'_after']=' '.join(map(str,bp[p*3:min(N,p*3+3)]))
   rows.append(row)
  with (D/'swap_details.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  out['swap_distribution']=dict(page_reducing=sum(r['delta_pages']<0 for r in rows),page_increasing=sum(r['delta_pages']>0 for r in rows),page_unchanged=sum(r['delta_pages']==0 for r in rows),top10=sorted(rows,key=lambda r:r['delta_waves'])[:10])
(D/'layout_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
