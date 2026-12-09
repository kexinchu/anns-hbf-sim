import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,joblib
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier,export_text
cols=json.load(open('columns.json'));a=np.concatenate([np.fromfile(p,np.float32).reshape(-1,len(cols)) for p in sorted(Path('.').glob('features-*.bin'))]);a=a[np.lexsort((a[:,3],a[:,2],a[:,1],a[:,0]))];np.save('features.npy',a)
if Path('graph_incoming.npy').exists():
 a=np.concatenate([a,np.load('graph_incoming.npy')],axis=1);cols+=['direct_neighbor_support','page_parent_edge_support','best_linking_parent_rank'];np.save('features_extended.npy',a)
old={x['query']:x['ids'] for x in map(json.loads,open('/dev/shm/hbf-page-paths-10k-v21-20261207/answers.jsonl'))};count=0
for row in map(json.loads,open('replayed_answers.jsonl')):assert row['ids']==old[row['query']];count+=1
assert count==10000
stats=list(map(json.loads,open('query_stats.jsonl')));assert int(a[:,4].sum())==sum(x['fresh_next_parents'] for x in stats)
base=(a[:,1]>=2);early=base&(a[:,6]==1);fit=early&(a[:,0]<4000);cal=early&(a[:,0]>=4000)&(a[:,0]<5000);test=early&(a[:,0]>=5000);y=a[:,4].astype(bool)
sets={'score_old_front':[8,9,10,11,12,13,21,22],'plus_partial_rank':[8,9,10,11,12,13,21,22,7,18,19,20],'plus_graph':[8,9,10,11,12,13,21,22,7,18,19,20,14,15,16,17]}
if a.shape[1]>23:sets['plus_graph'] += [23,24,25]
results={};models={};predictions={}
for name,ix in sets.items():
 model=DecisionTreeClassifier(max_depth=4,min_samples_leaf=200,random_state=22);model.fit(a[fit][:,ix],y[fit]);pc=model.predict_proba(a[cal][:,ix])[:,1];cy=y[cal];chosen=None
 for t in sorted(np.unique(pc)):
  sel=pc>=t
  if sel.sum()>=200 and cy[sel].mean()>=.90:chosen=float(t);break
 threshold=chosen if chosen is not None else 1.1
 pr=model.predict_proba(a[:,ix])[:,1];predictions[name]=pr>=threshold;models[name]={'model':model,'features':ix,'threshold':threshold};Path(name+'-tree.txt').write_text(export_text(model,feature_names=[cols[i] for i in ix]));results[name]={'features':[cols[i] for i in ix],'threshold_from_calibration':threshold,'calibration_selected':int((pc>=threshold).sum()),'calibration_precision':float(cy[pc>=threshold].mean()) if (pc>=threshold).any() else None,'importance':dict(zip([cols[i] for i in ix],map(float,model.feature_importances_)))}
predictions['partial_top64']=np.ones(len(a),bool);predictions['partial_top8']=a[:,7]<=8;predictions['previous_fused_trigger']=(a[:,5]>0)&(a[:,14]>0)
# Complete-wave selection is deterministic but late, not a predictive model.
def metric(sel,mask):
 pred=sel&mask;tp=int(y[pred].sum());n=int(pred.sum());return {'selected':n,'correct':tp,'precision':tp/n if n else None,'recall_of_early_fresh_next_parents':tp/int(y[mask].sum()),'recall_of_all_fresh_next_parents':tp/int(y[base&(a[:,0]>=5000)].sum()),'queries_selected':int(len(np.unique(a[pred,0]))),'remaining_pages_median':float(np.median(a[pred,13])) if n else None}
for name,sel in predictions.items():results.setdefault(name,{});results[name]['heldout_early']=metric(sel,test);results[name]['actionable_heldout_early']=metric(sel&(a[:,14]>0),test)
joblib.dump(models,'models.joblib');np.savez_compressed('predictions.npz',**predictions)
res={'replay_answers_validated':count,'records':len(a),'all_fresh_next_expanded':int(y.sum()),'train_query_range':[0,4000],'calibration_query_range':[4000,5000],'validation_query_range':[5000,10000],'fit_early_rows':int(fit.sum()),'calibration_early_rows':int(cal.sum()),'validation_early_rows':int(test.sum()),'validation_early_positives':int(y[test].sum()),'validation_early_positives_with_novel_neighbors':int((y&test&(a[:,14]>0)).sum()),'validation_all_fresh_positives_after_prefix':int(y[base&(a[:,0]>=5000)].sum()),'validation_late_rows':int((base&(a[:,0]>=5000)&~early).sum()),'validation_late_precision':float(y[base&(a[:,0]>=5000)&~early].mean()),'rules':results}
Path('classification.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
