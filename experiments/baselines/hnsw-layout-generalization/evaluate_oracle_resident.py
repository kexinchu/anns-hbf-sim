from pathlib import Path
import json,time
import numpy as np
from bank_layout import fit_banks
from replay import Config,replay,summarize,relaxed_latency_lower
root=Path(__file__).resolve().parent
trace=json.loads((root/'test_io_trace.json').read_text())
page=np.load(root/'frontier_oracle_resident.npy')
start=time.perf_counter()
bank=fit_banks(trace,page,slots=1)
np.save(root/'frontier_oracle_resident_banks.npy',bank)
print('bank_seconds',time.perf_counter()-start,flush=True)
result={'scope':'one shared test-fitted feasible layout, not global optimum','per_query':{},'summaries':{}}
for name,config in [('full',Config(vector_bytes=512)),('useful',Config(vector_bytes=512,output='useful')),('host256',Config(vector_bytes=512,host_cache_pages=256))]:
 rows=replay(trace,page,bank,config)
 result['per_query'][name]=rows
 result['summaries'][name]=summarize(rows)
 print(name,result['summaries'][name],flush=True)
result['optimistic_mean_lower_us']=np.mean([relaxed_latency_lower(q,Config(vector_bytes=512)) for q in trace])
result['seconds']=time.perf_counter()-start
(root/'oracle_resident_result.json').write_text(json.dumps(result,indent=2))
