"""Cross-check read-only run archives for T076."""
from independent_route import *
seen=set()
for rid in ['oracle-001','oracle-002','route-001','tighten-001']:
    p=E/'results'/rid
    j=read(p/'run.json')
    assert j['status']=='completed' and j['exit_code']==0 and j['run_id']==rid
    assert j['experiment_id']=='E026' and j['started_at']<j['finished_at']
    assert j['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
    assert j['environment']['threads']<=2 and j['environment']['lock']=='/tmp/anns-e026-'+rid.split('-')[0]+'.lock'
    files={str(f.relative_to(ROOT)) for f in (p/'raw').iterdir() if f.is_file()}
    assert set(j['raw_paths'])==set(j['raw_sha256'])==files
    for hashes in (j['source_versions']['sha256'],j['dataset']['sha256'],j['raw_sha256']):
        for f,v in hashes.items():
            assert sha(ROOT/f)==v,(rid,f)
            seen.add(f)
    print('PASS',rid,len(files),'outputs')
print('PASS four archives,',len(seen),'unique SHA-256 paths')
