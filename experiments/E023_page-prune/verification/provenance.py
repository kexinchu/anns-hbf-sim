"""T065. Archive hashes, failure retention, source snapshots, lock intervals."""
from ref import *
from datetime import datetime

def verify(names):
    seen={};locks=[];snapshots={sha(f):f for f in (E/'configs').rglob('*') if f.is_file()}
    for name in names:
        path=E/'results'/name
        obj=json.loads((path/'run.json').read_text())
        assert obj['experiment_id']=='E023' and obj['run_id']==name and obj['working_directory']==str(ROOT)
        assert obj['status'] in ['failed','completed'] and (obj['exit_code']==0)==(obj['status']=='completed')
        assert obj['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
        assert obj['created_at']<=obj['started_at']<obj['finished_at']
        assert all((ROOT/x).exists() for x in obj['config_paths'])
        files=set(str(x.relative_to(ROOT)) for x in (path/'raw').iterdir() if x.is_file())
        assert files==set(obj['raw_paths'])==set(obj['raw_sha256'])
        env=obj['environment']
        if name.startswith('index-'):
            assert obj['command'].endswith('code/bounds.py '+name)
            assert env['lock']=='/tmp/anns-e023-index.lock'
        else:
            assert obj['command'].startswith('bash experiments/E023_page-prune/code/reserve.sh '+name+' ')
            if 'gpu_start' in env:
                assert env['lock']=='build/laion-ivf/scale/data/30m.gpu.lock'
                assert 'RTX 4060 Laptop' in env['gpu_start'] and len(env['gpu_processes'].splitlines())==1
                locks.append((datetime.fromisoformat(obj['started_at']),datetime.fromisoformat(obj['finished_at']),name))
            else:assert env['lock']=='/tmp/anns-hbf-e023-cpu.lock'
        for section in [obj['dataset'],env]:
            for key in ['db','fixture']:
                if key not in section:continue
                src,size,mtime=section[key];actual=(ROOT/src).stat()
                assert (size,mtime)==(actual.st_size,actual.st_mtime_ns)
        for ix,hashmap in enumerate([obj['source_versions']['sha256'],obj['dataset']['sha256'],obj['raw_sha256']]):
            for p,digest in hashmap.items():
                src=ROOT/p
                if src==DB/'30m.f16':
                    assert ix==1 and 'db' in obj['dataset']
                    recent=json.loads(guard(path/'raw/summary.json').read_text())
                    assert digest==recent['database_sha256']
                    print('CHECK source 30m.f16 by stat and build SHA only')
                    continue
                if src not in seen:seen[src]=sha(src)
                if seen[src]!=digest:
                    assert ix==0 and digest in snapshots,(name,p,digest)
                    seen[snapshots[digest]]=digest
        print('PASS manifest',name,obj['status'],len(files),'raw',flush=True)
    locks.sort()
    assert all(x[1]<=y[0] for x,y in zip(locks,locks[1:]))
    elapsed=sum((y-x).total_seconds() for x,y,_ in locks)
    assert elapsed<=1800
    print('PASS',len(names),'runs',len(seen),'paths',len(locks),'exclusive GPU intervals',round(elapsed,3),'s')
if __name__=='__main__':
    verify(sys.argv[1:] or sorted(x.name for x in (E/'results').glob('*') if (x/'run.json').exists()))
