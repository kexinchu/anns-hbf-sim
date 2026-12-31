"""Nsight kernel anatomy, an untariffed one-batch sanity check."""
from pathlib import Path
import csv,json,sqlite3,statistics
import numpy as np
out=Path(__file__).resolve().parent
r=out.parent/'results'
p=r/'profile-001/raw';smoke=r/'smoke-001/raw'
assert json.loads((p.parent/'run.json').read_text())['status']=='completed'
for name in ('masks.u8','old.pages.i32','refs.u16','counts.csv'):
    assert (p/name).read_bytes()==(smoke/name).read_bytes()
assert np.array_equal(np.load(p/'trace.npz')['keys'],np.load(smoke/'trace.npz')['keys'])
db=sqlite3.connect((p/'gpu.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
rows=db.execute('SELECT s.value, (k.end-k.start)/1000.0 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start').fetchall()
expect=dict(mask_rows=7,make_owners=18,fold_owners=6,filter_lists=18,project96=12,test_box=6,test_fine=6,tally_slots=36,slot_prefix=36,emit_live=36)
with (out/'kernels.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['kernel','calls','mean_us','median_us','min_us','max_us'])
    for name,n in expect.items():
        d=[t for key,t in rows if key==name]
        assert len(d)==n and min(d)>0
        w.writerow([name,n,statistics.mean(d),statistics.median(d),min(d),max(d)])
db.close()
