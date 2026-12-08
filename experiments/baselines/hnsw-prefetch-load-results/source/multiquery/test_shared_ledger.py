import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from shared_load_ledger import shared_ledger
class LedgerTests(unittest.TestCase):
 def test_same_common_and_one_incremental_pool(self):
  a=shared_ledger('ordinary');b=shared_ledger('pq8t')
  self.assertEqual(a['common_search_control'],b['common_search_control'])
  for x in [a,b]:
   self.assertEqual(x['incremental']['pool_bytes'],16*1024*1024)
   self.assertLessEqual(x['incremental']['accounted_bytes'],16*1024*1024)
   self.assertEqual(x['common_search_control']['total_bytes'],13216000)
  self.assertEqual(a['incremental']['cache_pages'],3958)
  self.assertEqual(b['incremental']['cache_pages'],1907)
 def test_only_private_scratch_scales_with_concurrency(self):
  a=shared_ledger('pq8t',max_active=16);b=shared_ledger('pq8t',max_active=32)
  self.assertEqual(a['incremental']['code_bytes'],8000000)
  self.assertEqual(a['incremental']['code_bytes'],b['incremental']['code_bytes'])
  self.assertEqual(b['incremental']['query_scratch_bytes'],2*a['incremental']['query_scratch_bytes'])
  self.assertEqual(b['incremental']['query_scratch_bytes'],294912)
 def test_source_lifetime_memory_reserved(self):
  p=shared_ledger('ordinary')['common_search_control']['per_query']
  self.assertEqual(p['frontier_raw_staging_bytes'],16384)
  self.assertEqual(p['deferred_free_source_page_reserve_bytes'],131072)
if __name__=='__main__':unittest.main()
