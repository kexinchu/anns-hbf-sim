import unittest,json,time,hashlib
from pathlib import Path
from hbf_model import *
from validate_trace import validate
OUT=Path(__file__).parent
class Checks(unittest.TestCase):
    def barrier(self,m,pages,**kw):return m.read_ranges([(p*PAGE,PAGE) for p in pages],destination_capacity_bytes=len(pages)*PAGE,**kw)
    def test_exact_rate(self):
        c=Config();self.assertEqual(c.link_bytes_s,3*10**12);self.assertEqual(ticks(4096,c.link_bytes_s),1366)
    def test_split_alignment(self):
        m=HBFModel(Config(mode='L3'));r=m.read_ranges([(4090,20)],destination_capacity_bytes=128)
        self.assertEqual([s['wire_bytes'] for s in r['segments']],[64,64]);self.assertEqual(r['delivery_bytes'],128)
    def test_mapping(self):
        c=Config();vals=[decode_page(p,c) for p in range(c.banks)]
        self.assertEqual(len(set(v[3] for v in vals)),1024);self.assertEqual(vals[16][:3],(0,0,1));self.assertEqual(vals[256][:3],(0,1,0))
    def test_cold_hot_pending(self):
        m=HBFModel();r=self.barrier(m,[0,0]);self.assertEqual(m.counters['sense_pages'],1);self.assertEqual(m.counters['inflight_merges'],1)
        t=m.now_ps;self.barrier(m,[0]);self.assertEqual(m.counters['sense_pages'],1);self.assertLess(m.now_ps-t,m.cfg.sense_ps)
    def test_same_cross_bank(self):
        a=HBFModel();self.barrier(a,[0,1024]);b=HBFModel();self.barrier(b,[0,1]);self.assertGreater(a.now_ps,b.now_ps+2_000_000)
    def test_fifo_lru(self):
        counts=[]
        for policy in ('fifo','lru'):
            m=HBFModel(Config(replacement=policy))
            for p in [0,1024,0,2048,0]:self.barrier(m,[p])
            counts.append(m.counters['sense_pages'])
        self.assertEqual(counts,[4,3])
    def test_receiver_release(self):
        m=HBFModel(Config(mode='L3',receiver_bytes=4096));ids=m.submit_ranges([(0,8192)])
        with self.assertRaises(ValueError):m.release(ids[0])
        first=m.next_ready()
        with self.assertRaises(RuntimeError):m.next_ready()
        m.release(first);second=m.next_ready();m.release(second)
        with self.assertRaises(ValueError):m.release(second)
        self.assertEqual(m.max_rx,4096);self.assertEqual(m.rx_used,0)
    def test_knowledge_parent(self):
        m=HBFModel(Config(mode='L3'));r=self.barrier(m,[0],compact=True);old=r['completed_ps'];m.advance_to(old+5000)
        r2=self.barrier(m,[1],known_at_ps=old,parent_barriers=[r]);self.assertEqual(r2['segments'][0]['known_ps'],old)
        self.assertEqual(r2['segments'][0]['submit_ps'],old+5000)
        with self.assertRaises(ValueError):m.submit_ranges([(8192,64)],known_at_ps=0,parent_barriers=[r])
    def test_compact(self):
        m=HBFModel(Config(trace_limit=4));r=self.barrier(m,range(100),compact=True)
        self.assertFalse(m.requests);self.assertEqual(r['segment_count'],100);self.assertEqual(len(m.trace),4);self.assertEqual(r['segments'],[])
    def test_destination(self):
        m=HBFModel()
        with self.assertRaises(ValueError):m.read_ranges([(0,PAGE)],destination_capacity_bytes=1)
    def test_capacity_timeline(self):
        m=HBFModel(Config(receiver_bytes=8192,local_write_bytes_s=600_000_000_000));self.barrier(m,range(100))
        self.assertLessEqual(m.max_rx,8192)
        for event in ('link_start','local_write_start'):
            rows=[r for r in m.trace if r['event']==event]
            for a,b in zip(rows,rows[1:]):self.assertLessEqual(a['end_ps'],b['t_ps'])
        for ch in range(16):
            rows=[r for r in m.trace if r['event']=='core_start' and r['channel']==ch]
            for a,b in zip(rows,rows[1:]):self.assertLessEqual(a['end_ps'],b['t_ps'])
    def test_independent_trace_and_mutation(self):
        m=HBFModel(Config(receiver_bytes=8192));self.barrier(m,list(range(80))+[0,1,1024])
        r=validate(m.trace,m.cfg);self.assertEqual(r['requests'],83)
        bad=[dict(x) for x in m.trace]
        next(x for x in bad if x['event']=='link_start')['end_ps']=0
        with self.assertRaises(AssertionError):validate(bad,m.cfg)
    def test_overlap_conservative(self):
        times=[]
        for overlap in (False,True):
            m=HBFModel(Config(sense_core_overlap=overlap));self.barrier(m,[0,1024,2048,3072]);times.append(m.now_ps)
        self.assertLess(times[1],times[0])

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks);res=unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():raise SystemExit(1)
    rows=[]
    for mode,banks,sense,n in [('L3',1024,3,10000),('L3',1024,3,100000)]+[('P3',b,s,32768) for b in (1024,4096) for s in (3,10,20)]:
        c=Config(mode=mode,banks_per_die=banks//64,sense_ps=sense*1000000,trace_limit=0)
        m=HBFModel(c);start=time.perf_counter();r=m.read_ranges([(0,n*PAGE)],destination_capacity_bytes=n*PAGE,compact=True);elapsed=time.perf_counter()-start
        bound=min(c.link_bytes_s,c.local_write_bytes_s,c.core_bytes_s,banks*PAGE/(sense*1e-6)) if mode=='P3' else min(c.link_bytes_s,c.local_write_bytes_s)
        rate=n*PAGE/(r['completed_ps']/PS)
        assert rate<=bound*(1+1e-9),(rate,bound)
        if mode=='L3':assert rate>bound*.998
        rows.append(dict(mode=mode,banks=banks,sense_us=sense,pages=n,model_ps=r['completed_ps'],wall_seconds=elapsed,bytes_s=rate,analytic_bound_bytes_s=bound,requests_retained=len(m.requests),receiver_peak=m.max_rx))
    (OUT/'test_results.json').write_text(json.dumps(dict(unit_tests=res.testsRun,successful=True,benchmarks=rows),indent=2)+'\n')
    print(json.dumps(rows,indent=2))
