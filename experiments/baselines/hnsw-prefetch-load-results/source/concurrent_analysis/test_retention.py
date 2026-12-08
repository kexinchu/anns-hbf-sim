import sys
from pathlib import Path
import numpy as np
from shared_simulator import *
c=Config(banks=1,channels=1,slots=1,credits=4,sense_us=10,page_bytes=1000,channel_bytes_per_us=1000,host_cache_pages=1,max_active=3,exact_per_vector_us=30,record_operations=True)
qs=[dict(demands=[[v]],compute_counts=[1]) for v in [0,1,0]]
rs=[dict(request_id=i,query_index=i,arrival_us=t) for i,t in enumerate([0,12,24])]
r=run_stream(qs,rs,np.arange(4),np.zeros(4,int),c)
assert r['global']['senses']==3
assert r['global']['max_deferred_source_pages']>=1
ops=r['operations'];assert [o['page'] for o in ops]==[0,1,0]
assert ops[0]['last_source_release_us']>=41
assert ops[0]['seq']!=ops[2]['seq']
assert all(o.get('source_refs',0)==0 for o in ops)
print('retention eviction/reread/version/release PASS')
