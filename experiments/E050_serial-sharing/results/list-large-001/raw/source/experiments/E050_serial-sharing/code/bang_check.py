"""Independent CPU walk of the single-query page lists and the saved GPU slots."""
from pathlib import Path
from collections import Counter
import csv,json,sys,hashlib
import numpy as np

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main(out,raw):
    assert all(sha(Path(p))==h for p,h in json.loads((raw/'inputs.json').read_text()).items())
    run=json.loads((raw.parent/'run.json').read_text())
    assert run['status']=='completed'
    for p,h in run['raw_sha256'].items():
        assert sha(Path(p))==h
    frozen=Path('build/tier30/graph/test.L77.r3.m2')
    spans=np.fromfile(str(frozen)+'.spans','<i8').reshape(-1,2)
    cuts=np.fromfile(str(frozen)+'.cuts','<i8').reshape(-1,7)
    ids=np.fromfile(str(frozen)+'.ids','<u8').reshape(-1,10)
    parents=[]
    for start,stop in spans:
        first,last=cuts[:,0].searchsorted([start,stop])
        parents.extend([[int(v) for v in col if v>=0] for col in cuts[first:last,3:].T])
    assert len(parents)==1024 and sum(map(len,parents))==90160
    assert all(set(row)<=set(q) for row,q in zip(ids,parents))
    gt=np.load('build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    hit=sum(len(set(e)&set(row)) for e,row in zip(gt,ids))
    assert hit==9737
    counts=Counter()
    for p in sorted((raw/'traces').glob('bang*.npz')):
        with np.load(p) as z, np.load(raw/'owners'/p.name) as t:
            b=int(z['B']);l1=str(z['level'])=='L1'
            # Match batch and query identity without using the emitter's page set.
            owner=t['owner']; sizes=t['counts']; index=0; command=0; batch=0
            pages=z['pages']; batches=z['batch']; offs=z['cuts']
            for first in range(0,len(parents),b):
                query=parents[first:first+b]
                resident={};use=set()
                for j in range(max(map(len,query))):
                    live=[(q,row[j]) for q,row in enumerate(query) if j<len(row)]
                    if l1: live.sort(key=lambda item:item[1])
                    added=[]
                    for q,node in live:
                        page,k=divmod(node,3)
                        key=(0 if l1 else q,page)
                        if key not in resident:
                            resident[key]=len(resident)
                            added.append(page)
                        assert owner[index,q]==resident[key]*3+k
                        use.add(node)
                    counts['owners']+=len(live)
                    counts['waves']+=1
                    assert sizes[index]==len(added)
                    if added:
                        assert batches[command]==batch
                        assert pages[offs[command]:offs[command+1]].tolist()==added
                        counts['command_rounds']+=1
                        counts['pages']+=len(added)
                        command+=1
                    index+=1
                assert z['useful_bytes'][batch]==len(use)*1024
                batch+=1
            assert index==len(owner) and command==len(batches)
            counts['shapes']+=1
            paid=t['events']*np.maximum(1,t['wall']/t['events'].sum(2))[:,:,None]
            np.testing.assert_array_equal(paid,t['paid'])
            main,sync=np.median(paid,axis=0)
            np.testing.assert_allclose(np.bincount(batches,z['planner_us']),main)
            np.testing.assert_allclose(z['sync_batch_us'],sync)
            np.testing.assert_allclose(np.bincount(batches,z['pre_us']+z['post_us']),z['raw_batch_us']+main)
            print(p.name,'pages',len(pages),'hits',hit,'planner',round(main.sum(),3),'PASS')
    assert counts['shapes']==28 and counts['owners']==28*90160
    print(counts)
    (out/'checked.json').write_text(json.dumps(counts,indent=2)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
