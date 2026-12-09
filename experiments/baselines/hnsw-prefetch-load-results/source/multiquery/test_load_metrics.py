import unittest
from load_metrics import stream_metrics
class Tests(unittest.TestCase):
 def test_drain_not_completed_only(self):
  rs=[dict(request_id=i,phase='warmup' if i==0 else 'measure',arrival_us=i*10,admission_us=i*10,completion_us=d) for i,d in enumerate([5,15,50])]
  m=stream_metrics({'requests':rs,'global':{'drain_end_us':60}},dict(measurement_start_us=10,measurement_end_us=30,total_requests=3,measure_requests=2),bootstrap_reps=0)
  self.assertEqual(m['completed_in_window'],1);self.assertEqual(m['query_count'],2)
  self.assertEqual(m['mean_response_us'],17.5);self.assertEqual(m['unfinished_measured_at_window_end'],1)
  self.assertEqual(m['physical_drain_after_window_us'],30)
 def test_admission_wait_included(self):
  rs=[dict(request_id=0,phase='measure',arrival_us=0,admission_us=30,completion_us=40)]
  m=stream_metrics({'requests':rs},dict(measurement_start_us=0,measurement_end_us=10,total_requests=1,measure_requests=1),bootstrap_reps=0)
  self.assertEqual(m['mean_response_us'],40);self.assertEqual(m['mean_service_response_us'],10);self.assertEqual(m['mean_admission_wait_us'],30)
if __name__=='__main__':unittest.main()
