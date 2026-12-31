"""Check every valid vector in the ten actual source groups and CUDA replay fingerprints."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from baseline import BASE, HERE, N, ROOT, digest
from sweep import RUN, verify_run, load


def verify_source():
    manifest=Path('/data/anns-hbf-e036/image-001/complete.json')
    img=load(manifest)
    row_file=Path(img['layout_run'])/'raw/rows.i32'
    assert digest(row_file)==img['rows_sha256']
    media=np.memmap(img['path'],'u1','r').reshape(9_375_000,4,1024)
    rows=np.memmap(row_file,'<i4','r').reshape(9_375_000,4)
    canonical=np.memmap(img['canonical_source'],'u1','r').reshape(30_000_000,1024)
    merged=hashlib.sha256()
    vectors=hashlib.sha256()
    groups={}
    total=pad=0
    for op in load(HERE/'baseline-001.json')['cases'][0]['alarms']:
        key=op['logical_key']
        stripe=key%256
        first=(key//2048)*524288+stripe
        ids=first+np.arange(2048)*256
        blobs=media[ids]
        refs=rows[ids]
        valid=refs>=0
        assert np.all(refs[valid]<len(canonical))
        vec=canonical[refs[valid]]
        np.testing.assert_array_equal(blobs[valid],vec)
        assert not blobs[~valid].any()
        vectors.update(vec)
        total+=len(vec);pad+=int((~valid).sum())
        merged.update(blobs)
        groups[str(key)]=dict(start=first,step=256,sha256=hashlib.sha256(blobs).hexdigest())
    assert total+pad==81920
    record=dict(manifest=digest(manifest),source_path=img['path'],sha256=merged.hexdigest(),groups=groups)
    return record,dict(valid_vectors=total,zero_padding=pad,source_rows_sha256=digest(row_file),
                       valid_canonical_sha256=vectors.hexdigest(),bytes=81920*1024)


def audit(folder,media):
    m=verify_run(folder)
    for key,h in m['source_versions']['sha256'].items():assert digest(folder/'raw/source'/key)==h
    assert not m['environment']['processes']
    trace=load(folder/'raw/trace.json')
    assert trace['media']==media and trace['corrupt_byte_check']==[2048,2047,0,1]
    assert trace['trigger_sha']==digest(RUN/'gpu-002/raw/triggers.csv')
    checked=[]
    for x in trace['cases']:
        assert x['gpu_bytes']<=7*2**30 and x['launches']==1
        assert x['acks']==x['published']==N and x['doorbells']==45163
        assert x['copies_bytes']==10*2048*4096
        assert x['relocated_checked_bytes']==x['relocated']*4096
        assert x['committed']==x['erased']==x['reclaimed']==10
        assert x['errors']==x['refs_left']==0
        p=RUN/trace['origin']/'raw'/x['case']
        meta=load(p/'stats.json')
        assert x['commit_refs']==meta['old_at_commit'] and x['relocated']==meta['remapped']
        assert x['sq_sha256']==digest(BASE/f'raw/input/commands{meta["rep"]}.bin')
        files={str(f.relative_to(ROOT)) for f in p.iterdir() if f.is_file()}
        assert files==set(x['inputs'])
        for key,h in x['inputs'].items():assert digest(ROOT/key)==h
        assert len(x['events'])==32*2+3*10 and x['events'][-1][1]==N
        checked.append(dict(case=x['case'],relocated=x['relocated'],refs_at_commit=x['commit_refs']))
    return dict(name=folder.name,sha256=digest(folder/'run.json'),cases=checked)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',nargs='+')
    if not __debug__:raise SystemExit(1)
    groups,summary=verify_source()
    summary['manifest']=groups
    summary['runs']=[audit(RUN/r,groups) for r in ap.parse_args().runs]
    print(json.dumps(summary,indent=2))
