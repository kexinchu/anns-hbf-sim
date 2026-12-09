import unittest
import numpy as np
import remote_experiment as e
from scenario_simulator import Config,replay_query
class Guard:
    def __getitem__(self,i): raise AssertionError('future raw distance accessed')
class CausalityAudit(unittest.TestCase):
    def test_arrivals_during_scoring_do_not_change_decision(self):
        old=e.UPPER;e.UPPER=np.zeros(10,dtype=bool)
        self.addCleanup(setattr,e,'UPPER',old)
        q={'queue':[[1],[]],'queue_scores':[[100.],[]], 'frontier_nodes':[[0],[]], 'frontier_predictions':[[[3]],[]], 'predictions':[[[]],[]], '_gated_exact':[Guard(),Guard()], 'demands':[[0],[2]],'compute_counts':[1,1]}
        profile={'exact_cache':{'warm_intercept_us':0.,'warm_per_vector_us':0.},'models':{'pq8':{'score_select_us_perwave':20.,'prep_us':0.}}}
        p=e.CausalPolicy(q,np.arange(10),np.zeros(10,dtype=bool),{'method':'pq8','timing_kind':'score_only','combine_cached':True},profile,[(np.array([100.]),np.array([1000.])),(np.array([]),np.array([]))])
        c=Config(banks=4,channels=4,slots=2,credits=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100.,host_cache_pages=8)
        r=replay_query(q,np.arange(10),config=c,policy=p,budget=4)
        self.assertEqual(p.scored_cached,0)
        self.assertEqual(r['prefetch_issued'],0)
        self.assertEqual(r['time_us'],31.)
    def test_standalone_rejects_resident_priority_mix(self):
        with self.assertRaises(AssertionError):
            e.CausalPolicy({},[],[],{'mode':'standalone','combine_cached':True},{})
if __name__=='__main__':unittest.main()
