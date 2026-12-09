import json,statistics as st,hashlib
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
p=Path(__file__).resolve().parent;z=np.load(p/'candidates.npz');X=z['X'];y=z['y'];q=z['query'];train=q<160;test=~train
assert set(q[train])==set(range(144,160)) and set(q[test])==set(range(160,176))
assert np.isfinite(X).all();features=json.loads((p/'features.json').read_text());blocks=json.loads((p/'blocks.json').read_text());waves=json.loads((p/'waves.json').read_text())
preds={'edge_sum':X[:,0], 'offline_exact_score':z['best']};models={};fitinfo={}
for name,columns in [('static_probe',list(range(5))),('known_node_probe',list(range(10)))]:
 model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=0))
 model.fit(X[train][:,columns],y[train]);preds[name]=model.decision_function(X[:,columns]);models[name]=model
 fitinfo[name]=dict(columns=[features[i] for i in columns],coef=model[-1].coef_[0].tolist(),intercept=model[-1].intercept_.tolist(),scale=model[0].scale_.tolist(),mean=model[0].mean_.tolist(),iterations=model[-1].n_iter_.tolist(),heldout_AUPRC=average_precision_score(y[test],preds[name][test]),heldout_AUROC=roc_auc_score(y[test],preds[name][test]))
records=[];gate_records=[]
for b,w in zip(blocks,waves):
 lo,hi,K=b['begin'],b['end'],b['K'];assert w['K']==K and w['pool']==hi-lo
 if K==0:continue
 local=np.arange(lo,hi);pg=z['page'][local];assert z['original'][local].sum()==K
 selections={'original':np.flatnonzero(z['original'][local])}
 for name,values in preds.items():selections[name]=np.lexsort((pg,-values[local]))[:K]
 for name,ii in selections.items():
  sel=local[ii];candidate_keys=[]
  for j in ii:
   for s,i in b['page_keys'][j]:candidate_keys.append((s,i,int(pg[j]),False,True))
  joint=sorted([(s,i,pg0,ex,False) for s,i,pg0,ex in b['reference']]+candidate_keys,key=lambda x:(-x[0],x[1]))[:128]
  next64=[r for r in joint if not r[3]][:64];joint_pages={r[2] for r in next64 if r[4]}
  if name in models:
   prob=1/(1+np.exp(-preds[name][sel]));gate_records.append(dict(query=b['query'],wave=b['wave'],rule=name,predicted_selected_mean=float(prob.mean()),pool_has_positive=bool(y[local].any()),actual_selected_fraction=float(y[sel].mean()),within_wave_auc=(roc_auc_score(y[local],preds[name][local]) if y[local].any() and not y[local].all() else None)))
  records.append(dict(query=b['query'],wave=b['wave'],rule=name,K=K,positive_pages=int(y[sel].sum()),joint_next64_pages=len(joint_pages),future_expanded_pages=int(z['future'][sel].sum()),answer_ancestor_pages=int(z['ancestor'][sel].sum()),selected_ids=z['page'][sel].tolist(),positive_ids=z['page'][sel][y[sel]].tolist(),joint_ids=sorted(joint_pages)))
summary=[];query_rows=[]
for split,qis in [('train',range(144,160)),('test',range(160,176))]:
 pool=[r for r in waves if r['query'] in qis]
 for rule in ['original']+list(preds):
  rr=[r for r in records if r['query'] in qis and r['rule']==rule];qq=[]
  for qi in qis:
   r0=[r for r in rr if r['query']==qi];a=dict(query=qi,split=split,rule=rule)
   a.update({k:sum(r[k] for r in r0) for k in ['K','positive_pages','joint_next64_pages','future_expanded_pages','answer_ancestor_pages']});a.update(distinct_selected=len(set(pg for r in r0 for pg in r['selected_ids'])),distinct_positive=len(set(pg for r in r0 for pg in r['positive_ids'])),distinct_joint_next64=len(set(pg for r in r0 for pg in r['joint_ids'])));qq.append(a);query_rows.append(a)
  den=sum(r['K'] for r in rr);d=dict(split=split,rule=rule,queries=len(qq),budget_per_query=den/len(qq),positive_pages_per_query=sum(r['positive_pages'] for r in rr)/len(qq),joint_next64_pages_per_query=sum(r['joint_next64_pages'] for r in rr)/len(qq),precision=sum(r['positive_pages'] for r in rr)/den,future_expanded_pages_per_query=sum(r['future_expanded_pages'] for r in rr)/len(qq),answer_ancestor_pages_per_query=sum(r['answer_ancestor_pages'] for r in rr)/len(qq))
  d.update(distinct_selected_per_query=st.mean(r['distinct_selected'] for r in qq),distinct_positive_per_query=st.mean(r['distinct_positive'] for r in qq),distinct_joint_next64_per_query=st.mean(r['distinct_joint_next64'] for r in qq))
  summary.append(d)
poolsummary=[]
for split,qis in [('train',range(144,160)),('test',range(160,176))]:
 rr=[r for r in waves if r['query'] in qis and r['K']>0]
 poolsummary.append(dict(pool_positive_distinct_per_query=st.mean(len(set(z['page'][(q==qi)&y])) for qi in qis),split=split,queries=len(qis),waves=len(rr),pool_per_query=sum(r['pool'] for r in rr)/len(qis),budget_per_query=sum(r['K'] for r in rr)/len(qis),pool_positive_per_query=sum(r['pool_next64'] for r in rr)/len(qis),budget_upper_per_query=sum(r['oracle_budget_upper'] for r in rr)/len(qis),original_positive_per_query=sum(r['original_next64'] for r in rr)/len(qis),waves_with_no_positive=sum(r['pool_next64']==0 for r in rr),waves_with_positive_enough_for_K=sum(r['pool_next64']>=r['K'] for r in rr),pool_future_expanded_per_query=sum(r['pool_future_expanded'] for r in rr)/len(qis),pool_answer_ancestors_per_query=sum(r['pool_answer_ancestors'] for r in rr)/len(qis)))
paired=[]
for name in preds:
 dif=[]
 for qi in range(160,176):
  a=next(r for r in query_rows if r['query']==qi and r['rule']=='original');b=next(r for r in query_rows if r['query']==qi and r['rule']==name);dif.append(b['joint_next64_pages']-a['joint_next64_pages'])
 paired.append(dict(rule=name,positive_queries=sum(d>0 for d in dif),equal_queries=sum(d==0 for d in dif),negative_queries=sum(d<0 for d in dif),joint_deltas=dif))
gate_summary=[]
for name in models:
 rr=[r for r in gate_records if r['query']>=160 and r['rule']==name];aa=[r['within_wave_auc'] for r in rr if r['within_wave_auc'] is not None]
 gate_summary.append(dict(rule=name,heldout_waves=len(rr),wave_any_positive_AUROC=roc_auc_score([r['pool_has_positive'] for r in rr],[r['predicted_selected_mean'] for r in rr]),within_wave_AUROC_macro=st.mean(aa),within_wave_AUROC_waves=len(aa)))
(p/'gate-diagnosis.json').write_text(json.dumps(dict(summary=gate_summary,waves=gate_records),indent=2))
(p/'summary.json').write_text(json.dumps(dict(pool=poolsummary,rules=summary,paired=paired,models=fitinfo,train_queries=list(range(144,160)),test_queries=list(range(160,176)),features=features,constant_features=[features[i] for i in range(X.shape[1]) if np.ptp(X[:,i])==0]),indent=2))
(p/'query-metrics.json').write_text(json.dumps(query_rows,indent=2));(p/'wave-metrics.json').write_text(json.dumps(records,indent=2))
print(json.dumps(dict(pool=poolsummary,rules=[r for r in summary if r['split']=='test'],paired=paired),indent=2))
