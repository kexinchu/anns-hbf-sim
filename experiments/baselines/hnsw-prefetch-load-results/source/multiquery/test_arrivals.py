import unittest
import numpy as np
from arrivals import make_stream
class StreamTests(unittest.TestCase):
 def test_cycles_are_permutations_and_paired(self):
  a=make_stream([9,2,7,1],1000,42);b=make_stream([9,2,7,1],1000,42)
  self.assertEqual(a,b)
  for c in range(5):self.assertEqual(sorted(r['query_id'] for r in a['records'] if r['cycle']==c),[1,2,7,9])
  self.assertEqual(a['metadata']['warmup_requests'],4);self.assertEqual(a['metadata']['measure_requests'],16)
 def test_rates_scale_time_not_order(self):
  a=make_stream([1,2,3],1000,7);b=make_stream([1,2,3],2000,7)
  self.assertEqual([r['query_index'] for r in a['records']],[r['query_index'] for r in b['records']])
  np.testing.assert_allclose([r['arrival_us'] for r in a['records']],np.array([r['arrival_us'] for r in b['records']])*2)
  self.assertEqual(a['metadata']['unit_interarrival_sha256'],b['metadata']['unit_interarrival_sha256'])
 def test_constant_measurement_window(self):
  a=make_stream([1,2],1000,3,1,4,'constant');m=a['metadata']
  self.assertEqual(m['measurement_start_us'],2000);self.assertEqual(m['measurement_end_us'],10000);self.assertEqual(m['measured_offered_qps'],1000)
if __name__=='__main__':unittest.main()
