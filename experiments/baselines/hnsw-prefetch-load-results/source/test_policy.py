"""Independent causal-access checks for root policy and prepare-before-cost API."""
import unittest
from collections import OrderedDict
import numpy as np
import experiment
from experiment import CausalPolicy
from simulator import Config,replay_query

class GuardedScores:
    def __init__(self,values,allowed=()):
        self.values=values;self.allowed=set(allowed);self.reads=[]
    def __getitem__(self,i):
        if i not in self.allowed:raise AssertionError(f'unavailable exact frontier score read: {i}')
        self.reads.append(i);return self.values[i]

class PolicyCausalityTests(unittest.TestCase):
    def setUp(self):
        old=experiment.UPPER;experiment.UPPER=np.zeros(32,dtype=bool)
        self.addCleanup(setattr,experiment,'UPPER',old)
        self.pages=np.arange(32,dtype=np.int32);self.pins=np.zeros(32,dtype=bool)
        self.state=dict(host=OrderedDict(),outstanding={},buffers=[],sensing=set(),now=0.)
        self.profile={'exact_cache':{'warm_intercept_us':.1,'warm_per_vector_us':.05,'cold_intercept_us':.2,'cold_per_vector_us':.1},
            'models':{m:{'score_select_us_perwave':2.,'cold_score_select_us_perwave':3.} for m in ['pq8','pq8c','pq8t']},
            'graph_us_by_parent_count':{'1':100.,'2':200.,'8':800.},
            'cold_graph_us_by_parent_count':{'1':200.,'2':400.,'8':1600.}}
    def query(self,frontier=(1,),frontgroups=((6,),),queue=(0,),queuegroup=((5,),),exact=None):
        return {'queue':[list(queue)],'queue_scores':[[100.] if queue else []],
            'frontier_nodes':[list(frontier)],'frontier_predictions':[[list(g) for g in frontgroups]],
            'predictions':[[list(g) for g in queuegroup]],'_gated_exact':[exact or GuardedScores([0.])],
            'demands':[list(frontier)],'compute_counts':[len(frontier)]}
    def policy(self,q,method,scores=None,**kw):
        spec={'method':method,'timing_kind':'score_only','queue_k':1,'new_k':1,**kw}
        return CausalPolicy(q,self.pages,self.pins,spec,self.profile,scores)
    def test_unavailable_truth_never_read(self):
        exact=GuardedScores([0.]);p=self.policy(self.query(exact=exact),'cached_exact')
        candidates,_=p.prepare(0,[],[],self.state)
        self.assertEqual(exact.reads,[]);self.assertEqual(candidates,[5]);self.assertEqual(p.scored_cached,0)
    def test_upper_pinned_and_current_host_only(self):
        exact=GuardedScores([0.,5.,7.,9.],allowed=[1,2,3]);experiment.UPPER[3]=True;self.pins[2]=True;self.state['host'][4]={}
        q=self.query(frontier=[1,2,3,4],frontgroups=[[10],[11],[12],[13]],exact=exact)
        p=self.policy(q,'cached_exact',new_k=3);candidates,cost=p.prepare(0,[],[],self.state)
        self.assertEqual(exact.reads,[1,2,3]);self.assertEqual(candidates,[11,12,13,5]);self.assertAlmostEqual(cost,.25)
    def test_ordinary_never_reads_cached_truth(self):
        exact=GuardedScores([0.]);self.state['host'][1]={}
        p=self.policy(self.query(exact=exact),'ordinary');candidates,cost=p.prepare(0,[],[],self.state)
        self.assertEqual(candidates,[5]);self.assertEqual(cost,0);self.assertEqual(exact.reads,[])
    def test_uncorrected_uses_surrogate_queue_scale(self):
        q=self.query();p=self.policy(q,'pq8',scores=[(np.array([50.]),np.array([70.]))])
        candidates,cost=p.prepare(0,[],[],self.state)
        self.assertEqual(candidates,[5]);self.assertEqual(cost,2.)
    def test_corrected_and_training_affine_use_exact_queue(self):
        for method in ['pq8c','pq8t']:
            q=self.query();p=self.policy(q,method,scores=[(np.array([100.]),np.array([70.]))])
            candidates,cost=p.prepare(0,[],[],self.state)
            self.assertEqual(candidates,[6,5]);self.assertEqual(cost,2.)
    def test_score_only_ignores_graph_cost_for_all(self):
        q=self.query()
        plain=self.policy(q,'ordinary');self.assertEqual(plain.prepare(0,[],[],self.state)[1],0.)
        scored=self.policy(q,'pq8',scores=[(np.array([100.]),np.array([70.]))]);self.assertEqual(scored.prepare(0,[],[],self.state)[1],2.)
        warm=self.policy(q,'pq8',scores=[(np.array([100.]),np.array([70.]))],timing_kind='warm');self.assertEqual(warm.prepare(0,[],[],self.state)[1],202.)
    def test_prepare_does_not_reinspect_arrivals_after_cost(self):
        exact=GuardedScores([0.]);q={'queue':[[1],[]],'queue_scores':[[100.],[]],
            'frontier_nodes':[[0],[]],'frontier_predictions':[[[3]],[]],'predictions':[[[]],[]],
            '_gated_exact':[exact,GuardedScores([])],'demands':[[0],[2]],'compute_counts':[1,1]}
        profile=dict(self.profile);profile['exact_cache']={'warm_intercept_us':20.,'warm_per_vector_us':0.}
        policy=CausalPolicy(q,self.pages,self.pins,{'method':'cached_exact','timing_kind':'score_only'},profile)
        cfg=Config(banks=4,channels=4,slots=2,credits=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100.,host_cache_pages=8)
        # The first current-demand vector arrives at11us, inside20us control.
        # It must not retroactively become a legal feature for that decision.
        result=replay_query(q,self.pages,config=cfg,policy=policy,budget=4)
        self.assertEqual(exact.reads,[]);self.assertEqual(policy.scored_cached,0)
        self.assertEqual(result['prefetch_issued'],0);self.assertEqual(result['time_us'],31.)
    def test_query_preparation_is_paid_before_first_read(self):
        cfg=Config(banks=2,channels=2,slots=2,credits=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100.,host_cache_pages=8)
        result=replay_query({'demands':[[0]],'preparation_us':7.},self.pages,config=cfg)
        self.assertEqual(result['time_us'],18.)

if __name__=='__main__':unittest.main()
