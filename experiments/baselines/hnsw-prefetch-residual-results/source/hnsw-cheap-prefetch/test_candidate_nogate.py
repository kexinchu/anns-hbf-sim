import unittest
import numpy as np
from candidate_twophase_experiment import CausalPolicy
class Tests(unittest.TestCase):
 def test_no_gate_is_unconditional_even_infinite_scores(self):
  q={'queue':[[0]],'queue_scores':[[float('inf')]],'frontier_nodes':[[1,2]],'frontier_predictions':[[[3],[4]]],'predictions':[[[5]]]}
  profile={'models':{'pq8t':{'prep_us':0.,'score_select_us_perwave':1.}}}
  scores=[(np.array([float('inf')]),np.array([float('inf'),float('inf')]))]
  p=CausalPolicy(q,np.arange(10),np.zeros(10,dtype=bool),{'method':'pq8t','timing_kind':'score_only','mode':'hybrid','new_k':2,'queue_k':0,'no_gate':True},profile,scores)
  candidates,cost=p.prepare(0,[],[],{'host':{},'outstanding':{}})
  self.assertEqual(candidates,[3,4]);self.assertEqual(cost,1.)
if __name__=='__main__':unittest.main()
