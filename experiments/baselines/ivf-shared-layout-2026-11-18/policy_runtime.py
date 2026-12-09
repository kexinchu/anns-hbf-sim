"""Serving-only immutable trained policy adapter. No GT or quality imports."""
import hashlib,json,ctypes
from pathlib import Path
import numpy as np
import lightgbm as lgb
from adaptive_r_policy import KS,budget_choices,confidence_choices

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class FastSingleRow:
 def __init__(self,booster):
  from lightgbm.basic import _LIB,_safe_call
  self.owner=booster;self.lib=_LIB;self.check=_safe_call;self.handle=ctypes.c_void_p()
  self.out=ctypes.c_double();self.length=ctypes.c_int64()
  self.check(self.lib.LGBM_BoosterPredictForMatSingleRowFastInit(booster._handle,
    ctypes.c_int(0),ctypes.c_int(0),ctypes.c_int(-1),ctypes.c_int(1),ctypes.c_int32(143),
    ctypes.c_char_p(b'num_threads=1'),ctypes.byref(self.handle)))
 def predict(self,x):
  x=np.ascontiguousarray(x,dtype='f8');assert x.size==143
  self.check(self.lib.LGBM_BoosterPredictForMatSingleRowFast(self.handle,
    x.ctypes.data_as(ctypes.c_void_p),ctypes.byref(self.length),ctypes.byref(self.out)))
  assert self.length.value==1
  return self.out.value
 def close(self):
  if self.handle.value:self.check(self.lib.LGBM_FastConfigFree(self.handle));self.handle=ctypes.c_void_p()
 def __del__(self):
  try:self.close()
  except Exception:pass
class Policy:
 def __init__(self,name,spec,models):
  self.name=name;self.spec=spec;self.models=models
  self.fast=[FastSingleRow(models['budget'])] if name=='laet_transfer' else [FastSingleRow(m) for m in models['confidence']] if name=='confidence' else []
  self.required_features='none' if name=='fixed' else 'n' if name=='n_only' else 'confidence'
 def predict(self,q=None,geometry=None,runtime=None,N=None):
  p=self.spec;v=p['parameter'];name=self.name
  if name=='fixed':i=int(v)
  elif name=='n_only':i=int(v[0] if N<=p['n_threshold'] else v[1])
  else:
   x=np.r_[np.asarray(q),np.asarray(geometry),np.asarray(runtime),float(N)].reshape(1,-1)
   assert x.shape==(1,143) and np.isfinite(x).all()
   if name=='laet_transfer':
    pred=np.array([np.exp(self.fast[0].predict(x))]);i=int(budget_choices(pred,v)[0])
   elif name=='confidence':
    pred=np.maximum.accumulate(np.clip(np.array([m.predict(x) for m in self.fast]),0,1))[None,:]
    i=int(confidence_choices(pred,v)[0])
   else:raise ValueError(name)
  return int(KS[i])
def load_frozen(path):
 path=Path(path);m=json.loads(path.read_text());assert m['complete'] and m['test_used_for_selection'] is False
 assert lgb.__version__==m['lightgbm_version']=='4.6.0'
 from lightgbm.basic import _LIB
 assert _LIB._name in m['library_sha256']
 for name,h in m['library_sha256'].items():assert sha(name)==h
 for name,h in m['source_sha256'].items():assert sha(Path(__file__).parent/name)==h
 for name,h in m['model_sha256'].items():assert sha(path.parent/name)==h
 models={'budget':lgb.Booster(model_file=str(path.parent/'budget.txt')),
 'confidence':[lgb.Booster(model_file=str(path.parent/f'confidence{i}.txt')) for i in range(3)]}
 return {name:Policy(name,spec,models) for name,spec in m['policies'].items() if spec['qualified']}
