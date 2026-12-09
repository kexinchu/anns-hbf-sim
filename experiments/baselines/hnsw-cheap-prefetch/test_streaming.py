"""Synthetic causality/resource tests for streaming-only diagnostic fork."""
import unittest
from collections import OrderedDict
import numpy as np
import streaming_policy
from streaming_policy import StreamingExactPolicy
from streaming_simulator import Config,replay_query
from test_policy import GuardedScores

class StreamingTests(unittest.TestCase):
    def setUp(self):
        old=streaming_policy.UPPER;streaming_policy.UPPER=np.zeros(20,dtype=bool);self.addCleanup(setattr,streaming_policy,'UPPER',old)
        self.pages=np.arange(20);self.pins=np.zeros(20,dtype=bool);self.state={'host':OrderedDict()}
    def query(self,truth):
        return {'demands':[[0,1],[2]],'predictions':[[[]],[]],'queue':[[3],[]],
                'queue_scores':[[100.],[]],'frontier_nodes':[[0,1],[]],
                'frontier_predictions':[[[2],[4]],[]],'_gated_exact':[truth,GuardedScores([])]}
    def test_only_completed_current_page_truth_is_read(self):
        truth=GuardedScores([2.,1.]);q=self.query(truth);p=StreamingExactPolicy(q,self.pages,self.pins)
        self.assertEqual(p.prepare(0,[],[],self.state)[0],[]);self.assertEqual(truth.reads,[])
        truth.allowed.add(0);self.assertEqual(p.on_complete(0,0,self.state),[2]);self.assertEqual(truth.reads,[0])
        # Re-completing a page cannot read its exact score twice.
        self.assertEqual(p.on_complete(0,0,self.state),[2]);self.assertEqual(truth.reads,[0])
        truth.allowed.add(1);self.assertEqual(p.on_complete(0,1,self.state),[4]);self.assertEqual(truth.reads,[0,1])
    def test_sense_completion_does_not_release_raw_scores(self):
        class Probe:
            def __init__(self):self.completed=[]
            def prepare(self,*args):return [],0.
            def on_complete(self,wi,page,state):self.completed.append((wi,page,state['now']));return []
        p=Probe();c=Config(banks=2,channels=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100.)
        result=replay_query({'demands':[[0]]},self.pages,config=c,policy=p)
        self.assertEqual(p.completed,[(0,0,11.)]);self.assertEqual(result['senses'],1)
    def test_foreign_page_does_not_reveal_future_frontier(self):
        current=GuardedScores([2.,1.]);future=GuardedScores([0.]);q=self.query(current)
        q['frontier_nodes'][1]=[7];q['frontier_predictions'][1]=[[8]];q['_gated_exact'][1]=future
        p=StreamingExactPolicy(q,self.pages,self.pins);p.prepare(0,[],[],self.state)
        p.on_complete(0,7,self.state)
        self.assertEqual(current.reads,[]);self.assertEqual(future.reads,[])
    def test_no_callback_matches_parent_simulator(self):
        from simulator import replay_query as parent_replay
        c=Config(banks=4,channels=2,sense_us=10,page_bytes=100,channel_bytes_per_us=100.,host_cache_pages=2)
        q={'demands':[[0,1],[2,3],[0],[4]]}
        self.assertEqual(replay_query(q,self.pages,config=c),parent_replay(q,self.pages,config=c))
    def test_window_and_tail_do_not_spawn_free_work(self):
        class Probe:
            def __init__(self):self.times=[]
            def prepare(self,*args):return [],0.
            def on_complete(self,wi,page,state):self.times.append((page,state['now']));return [2,3,4]
        p=Probe();c=Config(banks=8,channels=8,sense_us=10,page_bytes=100,channel_bytes_per_us=100.)
        result=replay_query({'demands':[[0]]},self.pages,config=c,policy=p,budget=1)
        self.assertEqual(result['time_us'],11.);self.assertEqual(result['drain_time_us'],22.)
        self.assertEqual(result['prefetch_issued'],1);self.assertEqual(result['senses'],2)
        self.assertEqual(p.times,[(0,11.)]);self.assertEqual(result['wrong_prefetch'],1)
    def test_completed_data_can_start_before_other_frontier_finishes(self):
        truth=GuardedScores([2.,200.],allowed=[0,1]);q=self.query(truth);p=StreamingExactPolicy(q,self.pages,self.pins)
        # Page0 andpage1 share bank0: page0 returns11us, page1 returns21us.
        # Page2 is anotherbank, can sense from11us before frontierbarrier21us.
        bank=np.arange(20)%4;bank[1]=0;bank[2]=2
        c=Config(banks=4,channels=4,sense_us=10,page_bytes=100,channel_bytes_per_us=100.)
        result=replay_query(q,self.pages,bank,c,policy=p,budget=1)
        plain=replay_query(q,self.pages,bank,c,policy='none')
        self.assertEqual(result['time_us'],22.);self.assertEqual(plain['time_us'],32.)
        self.assertEqual(result['senses'],3);self.assertEqual(p.completion_exact_vectors,2)

if __name__=='__main__':unittest.main()
