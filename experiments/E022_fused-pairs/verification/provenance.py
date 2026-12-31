"""T061 independent manifest and GPU reservation audit. No accelerator required."""
from datetime import datetime
from reference import *
def verify(work):
    snapshot={sha(x):x for x in (E/'configs').rglob('*') if x.is_file()}
    cache={}
    locks=[]
    for name in work:
        folder=E/'results'/name
        meta=json.loads((folder/'run.json').read_text())
        assert meta['run_id']==name and meta['experiment_id']=='E022'
        assert meta['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
        assert meta['status'] in ['completed','failed']
        assert (meta['exit_code']==0)==(meta['status']=='completed')
        assert meta['created_at']<=meta['started_at']<meta['finished_at']
        assert meta['command'].startswith(f'bash experiments/E022_fused-pairs/code/reserve.sh {name} ')
        assert meta['working_directory']==str(ROOT)
        files={str(x.relative_to(ROOT)) for x in (folder/'raw').iterdir() if x.is_file()}
        assert files==set(meta['raw_paths'])==set(meta['raw_sha256'])
        env=meta['environment']
        if 'gpu_start' in env:
            assert env['lock']=='build/laion-ivf/scale/data/30m.gpu.lock'
            assert 'RTX 4060 Laptop' in env['gpu_start'] and len(env['gpu_processes'].splitlines())==1
            p,size,t=env['fixture'];actual=(ROOT/p).stat()
            assert (size,t)==(actual.st_size,actual.st_mtime_ns)
            locks.append((datetime.fromisoformat(meta['started_at']),datetime.fromisoformat(meta['finished_at']),name))
        else:
            assert env['lock']=='/tmp/anns-hbf-e022-cpu.lock'
        for key,group in [('source',meta['source_versions']['sha256']),('input',meta['dataset']['sha256']),('raw',meta['raw_sha256'])]:
            for fname,expected in group.items():
                loc=ROOT/fname
                if loc not in cache:cache[loc]=sha(loc)
                if cache[loc]!=expected:
                    assert key=='source' and expected in snapshot,(name,key,fname,expected,cache[loc])
                    cache[snapshot[expected]]=expected
        print('PASS manifest',name,meta['status'],len(files),'files')
    locks.sort()
    assert all(a[1]<=b[0] for a,b in zip(locks,locks[1:]))
    elapsed=sum((b-a).total_seconds() for a,b,_ in locks)
    assert elapsed<=1800
    print('PASS',len(work),'runs',len(cache),'paths and versions',len(locks),'GPU intervals',round(elapsed,3),'s')
if __name__=='__main__':
    verify(sys.argv[1:] or sorted(p.name for p in (E/'results').iterdir() if (p/'run.json').is_file()))
