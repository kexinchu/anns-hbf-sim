import unittest
import numpy as np
from remote_oracle_simulator import replay_query,Config
class OracleOrderingTests(unittest.TestCase):
    def test_prefetch_issues_before_early_compute(self):
        class P:
            def prepare(self,wi,*unused):
                self.exact_scored_this_wave=1 if wi==0 else 0
                self.post_issue_compute_us=3. if wi==0 else 0.
                return ([1] if wi==0 else []),0.
        cfg=Config(banks=2,channels=1,sense_us=2.,page_bytes=1,channel_bytes_per_us=1.,host_cache_pages=4,exact_per_vector_us=3.)
        q={'demands':[[],[1]],'compute_counts':[1,0]}
        result=replay_query(q,np.arange(2),config=cfg,policy=P(),budget=1)
        self.assertAlmostEqual(result['time_us'],3.)
        self.assertEqual(result['early_exact_vectors'],1)
        self.assertAlmostEqual(result['exact_at_barrier_us'],0.)
if __name__=='__main__':unittest.main()
