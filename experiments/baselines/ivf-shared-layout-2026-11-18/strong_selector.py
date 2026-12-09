"""Stable serving API. Requires a terminal development-qualified frozen policy.
One common selector budget, one RMM owner, no hidden host score export.
"""
import json
from pathlib import Path
import cupy as cp
from strong_selector_candidates_v2 import StrongSelector as Candidate

class StrongSelector:
 def __init__(self,max_n,max_r,stream):
  policy_path=Path(__file__).parent/'resident6/strong_selector_policy_v1.json'
  policy=json.loads(policy_path.read_text())
  assert policy['complete'] is True and policy['qualified_development_only'] is True
  method=policy['main_method'];feature=int(policy['feature_algorithm'])
  assert method in ('old','standard','air0','air1','air2','air3') and 0<=feature<=3
  semantics=policy['selection_semantics'];assert semantics in ('exact_score_index','arbitrary_boundary_ties')
  self.native=semantics=='arbitrary_boundary_ties';assert not self.native or method.startswith('air')
  free,_=cp.cuda.runtime.memGetInfo();self.budget=min(1024**3,int(free)-8*1024**2)
  self.stream=stream;self.feature_algorithm=feature;self.policy=policy
  self.main=Candidate(max_n,max_r,stream,method,budget_bytes=self.budget,feature_only=self.native)
  if method.startswith('air'):
   self.feature=self.main;self.shared_handle=True
  else:
   self.feature=Candidate(max_n,10,stream,'air'+str(feature),
                          budget_bytes=self.budget-self.main.bytes,feature_only=True)
   self.shared_handle=False
  assert self.bytes+512*1024**2<=self.budget
 @property
 def bytes(self):return self.main.bytes+(0 if self.shared_handle else self.feature.bytes)
 def select(self,scores,r):
  with self.stream:return self.main.native_select(scores,r) if self.native else self.main.select(scores,r)
 def nearest10_values(self,scores):
  # Returned view belongs to the selector; consume before select overwrites it.
  with self.stream:return self.feature.nearest10_values(scores,self.feature_algorithm)
 def ledger(self):
  main=self.main.ledger();feature=main if self.shared_handle else self.feature.ledger()
  peak=feature.get('rmm_peak_bytes',0)
  assert self.bytes+peak<=self.budget
  return dict(policy=self.policy,common_max_bytes=self.budget,payload_bytes=self.bytes,
   rmm_peak_bytes=peak,shared_handle=self.shared_handle,main=main,feature=feature)
 def close(self):
  if not self.shared_handle:self.feature.close()
  self.main.close()
