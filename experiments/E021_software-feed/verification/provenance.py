"""T057. Re-hash all recorded inputs, raw outputs, and executables, allowing saved snapshots."""
from fixed import *
def check(names):
    known={};variants={sha(p):p for p in (E/'configs/versions').glob('*') if p.is_file()}
    spans=[]
    for name in names:
        src=E/'results'/name
        desc=json.loads((src/'run.json').read_text())
        assert desc['run_id']==name and desc['experiment_id']=='E021'
        assert desc['status'] in ('completed','failed')
        assert (desc['exit_code']==0)==(desc['status']=='completed')
        assert desc['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
        assert desc['working_directory']==str(ROOT)
        assert desc['created_at']<=desc['started_at']<desc['finished_at']
        assert desc['command'].startswith(f'bash experiments/E021_software-feed/code/reserve.sh {name} ')
        assert set(str(p.relative_to(ROOT)) for p in (src/'raw').iterdir() if p.is_file())==set(desc['raw_paths'])==set(desc['raw_sha256'])
        env=desc['environment']
        if 'gpu_start' in env:
            assert env['lock']=='build/laion-ivf/scale/data/30m.gpu.lock'
            assert 'RTX 4060 Laptop' in env['gpu_start']
            assert len(env['gpu_processes'].splitlines())==1
            img,size,ts=env['fixture'];st=(ROOT/img).stat()
            assert (st.st_size,st.st_mtime_ns)==(size,ts)
            spans.append((desc['started_at'],desc['finished_at'],name))
        else:assert '/tmp/anns-hbf-e021-cpu.lock'==env['lock']
        for kind,lookup in [('code',desc['source_versions']['sha256']),('input',desc['dataset']['sha256']),('result',desc['raw_sha256'])]:
            for relative,h in lookup.items():
                p=ROOT/relative
                if p not in known:known[p]=sha(p)
                if known[p]!=h:
                    assert kind=='code' and h in variants,(kind,name,relative,h,known[p])
                    known[variants[h]]=h
        print('PASS',name,desc['status'],len(desc['raw_paths']),'raw',flush=True)
    spans.sort()
    assert all(x[1]<=y[0] for x,y in zip(spans,spans[1:]))
    print('PASS',len(names),'runs',len(known),'distinct hashes',len(spans),'GPU-lock intervals')
if __name__=='__main__':
    check(sys.argv[1:] or sorted(p.name for p in (E/'results').iterdir() if (p/'run.json').exists()))
