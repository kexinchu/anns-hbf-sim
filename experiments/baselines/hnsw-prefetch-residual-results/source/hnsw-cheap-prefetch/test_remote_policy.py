import unittest
import numpy as np
import remote_experiment as e
from scenario_simulator import Config,replay_query
class Poison:
    def __getitem__(self,key):raise AssertionError('uncached truth was accessed')
class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.saved=e.UPPER;e.UPPER=np.zeros(100,dtype=bool)
        self.vp=np.arange(100);self.pins=np.zeros(100,dtype=bool)
        self.profile={'exact_cache':{'warm_intercept_us':.1,'warm_per_vector_us':.2},'models':{m:{'score_select_us_perwave':.2,'prep_us':0.} for m in ['pq4c','pca4']}}
    def tearDown(self):e.UPPER=self.saved
    def q(self,fn,exact):
        return {'queue':[[10]],'queue_scores':[[10.]],'frontier_nodes':[fn], '_gated_exact':exact,
                'predictions':[[[50]]],'frontier_predictions':[[[20+i] for i in range(len(fn))]]}
    def runp(self,q,fs,host=(),method='pq4c',qs=(10.,)):
        spec={'method':method,'timing_kind':'score_only','combine_cached':True,'new_k':1,'queue_k':1,'gate':1.}
        p=e.CausalPolicy(q,self.vp,self.pins,spec,self.profile,[(np.array(qs),np.array(fs))]);p.page_bank=self.vp
        out,cost=p.prepare(0,[],[],{'host':set(host),'outstanding':{}});return p,out,cost
    def test_no_uncached_exact_access(self):
        p,out,cost=self.runp(self.q([1],Poison()),[5.]);self.assertEqual(out,[20,50]);self.assertAlmostEqual(cost,.2)
    def test_all_cached_skips_approx_and_uses_truth(self):
        p,out,cost=self.runp(self.q([1],[[20.]]),[1.],host=[1]);self.assertEqual(out,[50]);self.assertEqual(p.approx_skipped_waves,1);self.assertEqual(p.score_code_bytes,0);self.assertAlmostEqual(cost,.3)
    def test_calibrated_union_and_credit(self):
        p,out,cost=self.runp(self.q([1,2],[[4.,99.]]),[99.,2.],host=[1]);self.assertEqual(out,[21,50]);self.assertEqual(p.exact_scored_this_wave,1);self.assertEqual(p.approx_scored_vectors,1);self.assertAlmostEqual(cost,.5)
    def test_raw_reference_stays_surrogate_scale(self):
        p,out,cost=self.runp(self.q([1,2],[[4.,99.]]),[.2,.3],host=[1],method='pca4',qs=[1000.]);self.assertEqual(out,[20,50])
    def test_stable_frontier_tie(self):
        p,out,cost=self.runp(self.q([9,1],[[99.,99.]]),[2.,2.]);self.assertEqual(out,[20,50])
    def test_metadata_only_ready_gate_reads_no_scores(self):
        q=self.q([1],Poison())
        spec={'method':'pq4c','timing_kind':'score_only','combine_cached':True,'skip_ready_frontier':True,'queue_k':0,'mode':'hybrid'}
        p=e.CausalPolicy(q,self.vp,self.pins,spec,self.profile,Poison())
        out,cost=p.prepare(0,[],[],{'host':{1},'outstanding':{}})
        self.assertEqual(out,[50]);self.assertEqual(cost,0.);self.assertEqual(p.exact_scored_this_wave,0)
        self.assertEqual(p.ready_frontier_skips,1);self.assertEqual(p.prep_charged_us,0.)
    def test_prep_once_on_first_active_wave(self):
        self.profile['models']['pq4c']['prep_us']=3.
        p,out,cost=self.runp(self.q([1],Poison()),[5.])
        self.assertAlmostEqual(cost,3.2);self.assertAlmostEqual(p.prep_charged_us,3.)
        _,second=p.prepare(0,[],[],{'host':set(),'outstanding':{}})
        self.assertAlmostEqual(second,.2);self.assertAlmostEqual(p.prep_charged_us,3.)
    def test_all_resident_never_prepares(self):
        self.profile['models']['pq4c']['prep_us']=3.
        p,out,cost=self.runp(self.q([1],[[20.]]),[1.],host=[1])
        self.assertAlmostEqual(cost,.3);self.assertEqual(p.prep_charged_us,0.);self.assertFalse(p.prep_done)
class CreditTests(unittest.TestCase):
    def test_no_double_charge(self):
        cfg=Config(banks=2,channels=1,host_cache_pages=4,exact_intercept_us=.1,exact_per_vector_us=1.)
        class Early:
            def prepare(self,*args):self.exact_scored_this_wave=1;return [],1.1
        q={'demands':[[]],'compute_counts':[1]}
        baseline=replay_query(q,np.arange(2),config=cfg,policy='none');early=replay_query(q,np.arange(2),config=cfg,policy=Early())
        self.assertAlmostEqual(baseline['time_us'],1.1);self.assertAlmostEqual(early['time_us'],1.1)
    def test_partial_credit_retains_split_intercept(self):
        cfg=Config(banks=2,channels=1,host_cache_pages=4,exact_intercept_us=.1,exact_per_vector_us=1.)
        class Early:
            def prepare(self,*args):self.exact_scored_this_wave=1;return [],1.1
        q={'demands':[[]],'compute_counts':[2]}
        self.assertAlmostEqual(replay_query(q,np.arange(2),config=cfg,policy=Early())['time_us'],2.2)
if __name__=='__main__':unittest.main()
