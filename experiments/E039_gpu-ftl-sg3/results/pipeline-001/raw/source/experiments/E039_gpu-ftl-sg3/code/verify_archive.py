"""Verify a portable receipt in isolation and reject an altered group bill."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
from record import E, ROOT, sha, rel

def main(target):
    assert __debug__
    src=E/'analysis/result-001/ledgers.zip'
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        with ZipFile(src) as z:
            for name in ('record.py','report.py'):
                key=rel(E/'code'/name)
                file=w/key
                file.parent.mkdir(parents=True,exist_ok=True)
                assert hashlib.sha256(z.read(key)).hexdigest()==sha(ROOT/key)
                file.write_bytes(z.read(key))
            corrupt=w/'altered.zip'
            edited=0
            with ZipFile(corrupt,'x') as bad:
                for item in z.infolist():
                    payload=z.read(item)
                    if item.filename.endswith('/matrix-001/raw/plane-2-r0/groups.csv'):
                        payload+=b'\n'
                        edited+=1
                    bad.writestr(item.filename,payload)
        assert edited==1
        def check(inp,dest):
            return subprocess.run([sys.executable,'-B','-S',str(w/rel(E/'code/report.py')),str(w/dest),str(inp)],
                                   capture_output=True,text=True,cwd=w)
        p=check(src,'valid')
        assert p.returncode==0,p.stderr
        sums={}
        for name in ('summary.csv','pooled.json'):
            assert sha(w/'valid'/name)==sha(src.parent/name)
            sums[name]=sha(w/'valid'/name)
        p=check(corrupt,'altered')
        assert p.returncode and 'ValueError:' in p.stderr and 'groups.csv' in p.stderr
        with target.open('x') as f:
            json.dump(dict(archive_sha256=sha(src),outputs=sums,rows=16,
                           tamper_rejected=p.stderr.splitlines()[-1]),f,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
