import unittest
import numpy as np
from candidate_twophase_experiment import CausalPolicy
from twophase_scenario_simulator import Config,replay_query
class Tests(unittest.TestCase):
 def test_prequeue_width_and_dedup(self):
  q={'queue':[[1,2,3]],'predictions':[[[5,6],[6,7],[8]]]}
  for k,expected in [(1,[5,6]),(2,[5,6,7]),(8,[5,6,7,8])]:
   p=CausalPolicy(q,np.arange(20),np.zeros(20,dtype=bool),{'two_phase':True,'pre_queue_k':k},{})
   self.assertEqual(p.preissue(0,{}),expected)
 def test_early_completion_does_not_refund_admission(self):
  class Policy:
   def preissue(self,*args):return [1,2,3,4]
   def prepare(self,*args):return [5,6,7,8],100.
  q={'demands':[[0]],'compute_counts':[0]};c=Config(banks=16,channels=16,sense_us=1,page_bytes=1,channel_bytes_per_us=1,host_cache_pages=20)
  r=replay_query(q,np.arange(20),config=c,policy=Policy(),budget=3)
  self.assertEqual(r['phase1_issued'],3);self.assertEqual(r['phase2_issued'],0);self.assertEqual(r['prefetch_issued'],3)
if __name__=='__main__':unittest.main()
