"""Frozen finalist controls on the corrected independent test I/O traces."""
import json
from pathlib import Path
import numpy as np
from replay import Config,replay,summarize
from evaluate import layouts
R=Path(__file__).resolve().parent
traces=json.loads((R/'test_io_trace.json').read_text())
maps=layouts(1_000_000,8)
names=['original','gorder4096_strict','frontier_io4096_strict','porder4096_strict']
out={}
for tag,params in [
    ('useful',dict(output='useful')),
    ('host256',dict(host_cache_pages=256)),
    ('sense12',dict(sense_us=12.)),
]:
    cfg=Config(vector_bytes=512,**params)
    out[tag]={}
    for name in names:
        banks=None if name=='original' else np.load(R/'layouts'/f'{name}_banks.npy')
        rows=replay(traces,maps[name],banks,cfg)
        out[tag][name]={'summary':summarize(rows),'per_query':rows}
        print(tag,name,round(out[tag][name]['summary']['time_us'],3),flush=True)
    (R/'sensitivity_results.json').write_text(json.dumps(out,indent=2))
