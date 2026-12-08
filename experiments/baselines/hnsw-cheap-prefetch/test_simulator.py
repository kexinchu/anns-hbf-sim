"""Analytic event tests; run python -m unittest discover -s hnsw-prefetch."""
import unittest
from dataclasses import replace
import numpy as np
from simulator import Config,replay_query

class EventTests(unittest.TestCase):
    def setUp(self):
        self.c=Config(banks=2,channels=1,slots=2,credits=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100,host_cache_pages=4)
        self.p=np.arange(8)
    def runq(self,w,pred=None,**kw):
        return replay_query(dict(demands=w,predictions=pred or [[] for _ in w]),self.p,config=kw.pop('config',self.c),**kw)
    def test_cold_hit_host(self):
        r=self.runq([[0],[0]])
        self.assertEqual(r['time_us'],11);self.assertEqual(r['senses'],1);self.assertEqual(r['host_hits'],1)
    def test_zero_host_requires_transfer(self):
        r=self.runq([[0],[0]],config=replace(self.c,host_cache_pages=0))
        self.assertEqual(r['time_us'],12);self.assertEqual(r['senses'],1);self.assertEqual(r['page_outputs'],2)
    def test_bank_serial_and_channel_serial(self):
        self.assertEqual(self.runq([[0,2]])['time_us'],21)
        self.assertEqual(self.runq([[0,1]])['time_us'],12)
    def test_prefetch_merge(self):
        r=self.runq([[0],[1]],[[[1]],[]],policy='ordinary',budget=1)
        self.assertEqual(r['time_us'],12);self.assertEqual(r['senses'],2)
        self.assertEqual(r['prefetch_useful'],1);self.assertEqual(r['merged_demand'],1)
    def test_wrong_prefetch_drains(self):
        r=self.runq([[0]],[[[1]]],policy='ordinary',budget=1)
        self.assertEqual(r['time_us'],11);self.assertEqual(r['drain_time_us'],12)
        self.assertEqual(r['wrong_prefetch'],1);self.assertEqual(r['wrong_prefetch_bytes'],100)
    def test_posthoc_never_needed(self):
        r=self.runq([[0]],[[[1]]],policy='ordinary',budget=1)
        self.assertEqual(r['never_future_prefetch'],1)
        self.assertEqual(r['future_but_unused_prefetch'],0)
    def test_posthoc_future_needed_but_evicted(self):
        r=self.runq([[0],[3],[5],[1]],[[[1]],[],[],[]],policy='ordinary',budget=1,config=replace(self.c,host_cache_pages=1))
        self.assertEqual(r['never_future_prefetch'],0)
        self.assertEqual(r['future_but_unused_prefetch'],1)
        self.assertEqual(r['wrong_prefetch'],1)
    def test_resident_aware_host0_avoids_duplicate_prefetch(self):
        r=self.runq([[0],[1]], [[],[[0]]],policy='ordinary',budget=1,config=replace(self.c,host_cache_pages=0,skip_resident_prefetch=True))
        self.assertEqual(r['prefetch_issued'],0)
        self.assertEqual(r['page_outputs'],2)
    def test_no_free_cancellation(self):
        r=self.runq([[0],[2]],[[[3]],[]],policy='ordinary',budget=1)
        self.assertEqual(r['senses'],3);self.assertEqual(r['page_outputs'],3)
    def test_speculative_bank_conflict_nonpreemptive(self):
        base=self.runq([[0],[4]])
        r=self.runq([[0],[4]],[[[2]],[]],policy='ordinary',budget=1)
        self.assertEqual(base['time_us'],22)
        self.assertEqual(r['time_us'],31)
        self.assertEqual(r['demand_spec_bank_block_us'],9)
        self.assertEqual(r['wrong_prefetch'],1)
    def test_host_capacity_eviction_causes_transfer(self):
        r=self.runq([[0],[1],[0]],config=replace(self.c,host_cache_pages=1))
        self.assertEqual(r['time_us'],23)
        self.assertEqual(r['senses'],2)
        self.assertEqual(r['page_outputs'],3)
        self.assertEqual(r['host_evictions'],2)
    def test_fifo_eviction(self):
        r=self.runq([[0],[2],[4],[0]],config=replace(self.c,host_cache_pages=0))
        self.assertEqual(r['senses'],4);self.assertEqual(r['bank_evictions'],2)
    def test_compute_overlap_and_cost(self):
        r=self.runq([[0],[1]],[[[1]],[]],policy='ordinary',budget=1,config=replace(self.c,compute_us_per_wave=5))
        self.assertEqual(r['time_us'],21);self.assertEqual(r['compute_us'],10)
    def test_credit_serialization(self):
        r=self.runq([[0,1]],config=replace(self.c,credits=1))
        self.assertEqual(r['time_us'],22)

if __name__=='__main__': unittest.main()
