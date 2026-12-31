"""Write audit index. Verify original run digests and exported tables/graphics."""
from record import *
import csv
def index():
    logs=[]
    for f in sorted((E/'results').glob('*/run.json')):
        m=json.loads(f.read_text())
        assert m['status'] in ('completed','failed') and (m['exit_code']==0)==(m['status']=='completed')
        assert m['run_id']==f.parent.name and m['experiment_id']=='E057'
        for name,digest in m['raw_sha256'].items():
            assert sha(ROOT/name)==digest,name
        logs.append(dict(**{k:m[k] for k in ['run_id','status','started_at','finished_at','exit_code','command']},
                         resource=m['environment']['resource'],metadata=rel(f),files=len(m['raw_sha256'])))
    for folder,tag,exts in [('analysis','aggregate',('.csv',)),('figures','figures',('.png','.pdf'))]:
        rr=[r['run_id'] for r in logs if r['run_id'].startswith(tag+'-') and r['status']=='completed']
        assert rr
        for f in (E/'results'/rr[-1]/'raw').iterdir():
            if f.name.endswith(exts):assert sha(f)==sha(E/folder/f.name),f
    with (E/'analysis/runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=logs[0]);w.writeheader();w.writerows(logs)
    print('checked',len(logs),'runs and',sum(r['files'] for r in logs),'raw files')
if __name__=='__main__':index()
