"""Validate final local pointers, raw archives and their frozen source snapshots."""
import hashlib,json,re,sys
from pathlib import Path
E=Path('experiments/E028_bank-feedback')
dg={}
def hashfile(f):
    if f not in dg:
        with open(f,'rb') as file:dg[f]=hashlib.file_digest(file,'sha256').hexdigest()
    return dg[f]
for run in sorted((E/'results').glob('*/run.json')):
    obj=json.loads(run.read_text())
    if obj['status'] not in ['completed','failed']:
        assert '--partial' in sys.argv
        continue
    assert obj['exit_code']==0 if obj['status']=='completed' else obj['exit_code']!=0
    assert sorted(obj['raw_sha256'])==sorted(obj['raw_paths'])
    checks=[obj['raw_sha256'],obj['dataset'].get('sha256',{}),obj['source_versions']['sha256']]
    paths=checks[-1]
    for j,group in enumerate(checks):
        for name,h in group.items():
            f=Path(name)
            if hashfile(f)==h:continue
            # GPU scripts and simulator code evolve between runs. Their exact
            # archived copies are mandatory even for failed smoke runs.
            copies=[k for k,v in paths.items() if '/configs/' in k and f.name==Path(k).name and v==h]
            assert j==2 and any(hashfile(Path(k))==h for k in copies),(run,f)
    print(run.parent.name,obj['status'],*(len(t) for t in checks))
if '--partial' not in sys.argv:
    mds=[Path('README.md'),Path('docs/anns-optimizations/README.md'),*E.rglob('*.md')]
    for p in mds:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in link or link.startswith('#'):continue
            assert (p.parent/link.split('#')[0]).exists(),(p,link)
    print('PASS local links',len(mds))
print('PASS archived data, sources, manifests',len(dg))
