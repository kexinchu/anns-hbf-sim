import unittest
import numpy as np
from scenario_simulator import Config,distance_cost,replay_query

class DistanceCurveTests(unittest.TestCase):
    def cfg(self):
        return Config(banks=2,channels=1,slots=2,credits=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100,host_cache_pages=4,exact_cost_by_count={0:0.,1:1.5,2:3.,4:5.})
    def test_curve_and_zero(self):
        c=self.cfg()
        self.assertEqual(distance_cost(0,c),0.)
        self.assertEqual(distance_cost(1,c),1.5)
        self.assertEqual(distance_cost(3,c),4.)
        with self.assertRaises(ValueError):distance_cost(5,c)
    def test_remaining_work_not_linear_subtraction(self):
        class Early:
            exact_scored_this_wave=1
            def prepare(self,*args):return [],2.
        q=dict(demands=[[1]],predictions=[[]],compute_counts=[2])
        plain=replay_query(q,np.arange(2),config=self.cfg())
        early=replay_query(q,np.arange(2),config=self.cfg(),policy=Early())
        self.assertAlmostEqual(plain["time_us"],14.)
        self.assertAlmostEqual(early["time_us"],12.5)
        self.assertEqual(early["exact_at_barrier_vectors"],1)
        self.assertEqual(early["exact_at_barrier_us"],1.5)

if __name__=="__main__":unittest.main()
