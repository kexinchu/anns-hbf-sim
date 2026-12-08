"""Frozen LAET-derived budget regression and quality-confidence R control.
This is a transfer to PQ rerank width, not LAET's published nprobe algorithm.
No labels or cost are serving features. Train/calibration/test are external gates.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import lightgbm as lgb
KS=np.array([20000,50000,100000],dtype='i8')
PARAMS=dict(objective='regression',metric='l2',learning_rate=.05,num_leaves=31,
 min_data_in_leaf=20,num_threads=1,seed=20261201,deterministic=True,
 force_col_wise=True,verbosity=-1,feature_fraction=1.,bagging_fraction=1.)
ROUNDS=500
MULTIPLIERS=(.5,.75,1.,1.25,1.5,2.,3.,5.,10.)
THRESHOLDS=(.80,.85,.90,.925,.95,.975,1.,1.025,1.05,2.)
def validate_x(x):
 x=np.asarray(x,dtype='f8');assert x.ndim==2 and x.shape[1]==143 and np.isfinite(x).all();return x
def gate(h):
 h=np.asarray(h);return bool(h.mean()>=9.5-1e-12 and (h>=9).mean()>=.9-1e-12)
def fit(x,hits):
 assert lgb.__version__=='4.6.0'
 x=validate_x(x);h=np.asarray(hits);assert h.shape==(len(x),3) and np.all((h>=0)&(h<=10))
 # Minimum available budget meeting per-query recall .9; failures are explicitly
 # right-censored at Rmax and retained, never dropped or claimed reachable.
 good=h>=9;ix=np.where(good.any(1),good.argmax(1),2);y=np.log(KS[ix])
 budget=lgb.train(PARAMS,lgb.Dataset(x,label=y),num_boost_round=ROUNDS)
 confidence=[lgb.train(PARAMS,lgb.Dataset(x,label=h[:,i]/10.),num_boost_round=ROUNDS) for i in range(3)]
 return dict(budget=budget,confidence=confidence,censored_train=int((~good.any(1)).sum()))
def predictions(models,x):
 x=validate_x(x)
 return np.exp(models['budget'].predict(x,num_threads=1)),np.maximum.accumulate(np.clip(np.stack([m.predict(x,num_threads=1) for m in models['confidence']],axis=1),0,1),axis=1)
def budget_choices(pred,multiplier):return np.minimum(np.searchsorted(KS,np.asarray(pred)*multiplier,side='left'),2)
def confidence_choices(pred,threshold):
 good=np.asarray(pred)>=threshold;return np.where(good.any(1),good.argmax(1),2)
def calibrate(models,x,hits,costs):
 x=validate_x(x);h=np.asarray(hits);cost=np.asarray(costs);assert h.shape==cost.shape==(len(x),3) and np.isfinite(cost).all()
 bp,cp=predictions(models,x);rows=np.arange(len(x));result={}
 families={'laet_transfer':[(m,budget_choices(bp,m)) for m in MULTIPLIERS],
 'confidence':[(t,confidence_choices(cp,t)) for t in THRESHOLDS],
 'fixed':[(i,np.full(len(x),i,dtype='i8')) for i in range(3)],
 'n_only':[((i,j),np.where(x[:,-1]<=np.median(x[:,-1]),i,j)) for i in range(3) for j in range(3)]}
 for name,candidates in families.items():
  accepted=[]
  for parameter,choice in candidates:
   selected=h[rows,choice]
   if gate(selected):accepted.append((float(cost[rows,choice].mean()),str(parameter),parameter,choice))
  if not accepted:result[name]=dict(qualified=False);continue
  _,_,parameter,choice=min(accepted,key=lambda v:(v[0],v[1]))
  result[name]=dict(qualified=True,parameter=parameter,calibration_hits_mean=float(h[rows,choice].mean()),
    calibration_good_fraction=float((h[rows,choice]>=9).mean()),calibration_cost_us=float(cost[rows,choice].mean()),
    n_threshold=float(np.median(x[:,-1])) if name=='n_only' else None)
 return result
def apply(models,policies,x):
 x=validate_x(x);bp,cp=predictions(models,x);out={}
 for name,p in policies.items():
  if not p['qualified']:continue
  v=p['parameter']
  if name=='laet_transfer':out[name]=budget_choices(bp,v)
  elif name=='confidence':out[name]=confidence_choices(cp,v)
  elif name=='fixed':out[name]=np.full(len(x),v,dtype='i8')
  elif name=='n_only':out[name]=np.where(x[:,-1]<=p['n_threshold'],v[0],v[1])
 return out
