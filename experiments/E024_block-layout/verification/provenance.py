"""T069. Check code snapshots, archived outputs and recorded resource reservations."""
from common import *
from datetime import datetime
def verify(ids):
    seen=set();intervals=[];skips=set()
    previous={sha(p):p for p in (E/'configs').rglob('*') if p.is_file()}
    for rid in ids:
        folder=E/'results'/rid
        j=read(folder/'run.json')
        assert j['experiment_id']=='E024' and j['run_id']==rid and j['working_directory']==str(ROOT)
        assert j['status'] in ('completed','failed') and (j['status']=='completed')==(j['exit_code']==0)
        assert j['created_at']<=j['started_at']<j['finished_at']
        assert j['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
        assert all((ROOT/p).exists() for p in j['config_paths'])
        env=j['environment'];cmd=j['command'];gpu='gpu_start' in env
        if rid.startswith(('layout-','ref-')):
            name=rid.split('-')[0]
            assert ('/code/'+('layout' if name=='layout' else 'reference')+'.py '+rid) in cmd
            assert env['lock']==f'/tmp/anns-e024-{name}.lock'
        else:
            assert cmd.startswith('bash experiments/E024_block-layout/code/reserve.sh '+rid+' ')
            if gpu:
                assert env['lock']=='build/laion-ivf/scale/data/30m.gpu.lock'
                assert 'RTX 4060 Laptop' in env['gpu_start'] and len(env['gpu_processes'].splitlines())==1
                intervals.append((datetime.fromisoformat(j['started_at']),datetime.fromisoformat(j['finished_at']),rid))
            else:assert env['lock']=='/tmp/anns-hbf-e024-cpu.lock'
        files=set(str(x.relative_to(ROOT)) for x in (folder/'raw').iterdir() if x.is_file())
        assert files==set(j['raw_paths'])==set(j['raw_sha256'])
        for section in (env,j['dataset']):
            for field in ['fixture','db']:
                if field not in section:continue
                fn,size,mtime=section[field]
                a=(ROOT/fn).stat()
                assert (size,mtime)==(a.st_size,a.st_mtime_ns)
                skips.add(fn)
        for category,hashes in enumerate([j['source_versions']['sha256'],j['dataset']['sha256'],j['raw_sha256']]):
            for fn,expected in hashes.items():
                p=ROOT/fn
                if p in [S/'posting.f16.img',DB/'30m.f16']:
                    assert fn in skips
                    continue
                if sha(p)!=expected:
                    assert category==0 and expected in previous,(rid,fn,expected)
                    seen.add(previous[expected])
                seen.add(p)
        print('PASS archive',rid,j['status'],len(files),'outputs',flush=True)
    intervals.sort()
    assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
    used=sum((stop-start).total_seconds() for start,stop,_ in intervals)
    assert used<=1800
    print('PASS',len(ids),'manifests,',len(seen),'unique paths,',len(intervals),'GPU locks,',round(used,3),'seconds')
    print('Stat only',sorted(skips))
if __name__=='__main__':verify(sys.argv[1:] or sorted(x.name for x in (E/'results').iterdir() if (x/'run.json').is_file()))
