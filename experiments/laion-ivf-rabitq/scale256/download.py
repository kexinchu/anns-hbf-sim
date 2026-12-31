from concurrent.futures import ThreadPoolExecutor
import io
import json
import subprocess
from pathlib import Path
import numpy as np
from fetch import WORK, SHARDS, URL, get_range
def rows(i):
    p=subprocess.run(['curl','-fsSL','--max-time','25','--retry','2','-r','0-127',URL.format(i)],capture_output=True)
    if p.returncode: return 0
    f=io.BytesIO(p.stdout)
    np.lib.format.read_magic(f)
    shape,order,dtype=np.lib.format.read_array_header_1_0(f)
    assert dtype==np.float16 and not order and shape[1]==512
    return shape[0]
manifest=WORK/'30m.shards.json'
if manifest.exists():
    ids=json.loads(manifest.read_text())
else:
    with ThreadPoolExecutor(24) as ex:
        sizes=list(ex.map(rows,range(12,45)))
    ids=SHARDS+[i for i,n in zip(range(12,45),sizes) if n>=1000000][:20]
    assert len(ids)==30
    manifest.write_text(json.dumps(ids))
assert len(ids)==len(set(ids))==30 and ids[:10]==SHARDS and 1 not in ids
import fetch
fetch.SHARDS=ids
fetch.main()
