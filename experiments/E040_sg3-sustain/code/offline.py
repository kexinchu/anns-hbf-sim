"""Run the archived analysis in an isolated replica of its packaged layout."""
import hashlib, json, sys, tempfile, zipfile, subprocess
from pathlib import Path
n=Path(__file__).resolve().parents[1]
a=n/'analysis/result-002'
src=a/'ledgers.zip'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__:raise SystemExit('enable assertions')
with tempfile.TemporaryDirectory() as td:
    p=Path(td)
    with zipfile.ZipFile(src) as z:
        assert z.read('code/report.py')==(n/'code/report.py').read_bytes()
        assert sha(src)==json.loads((a/'pooled.json').read_text())['sha256']
        (p/'report.py').write_bytes(z.read('code/report.py'))
        (p/'b.zip').write_bytes(src.read_bytes())
        with zipfile.ZipFile(p/'bad.zip','x',zipfile.ZIP_DEFLATED) as z2:
            for name in z.namelist():
                data=z.read(name)
                if name=='refresh-001/raw/slice8-r1/moves.csv':data+=b'\n'
                z2.writestr(name,data)
    def check(stem):
        return subprocess.run([sys.executable,'-B','-S','report.py',stem,'--archive',stem+'.zip'],
                              cwd=p,text=True,capture_output=True)
    result=check('b')
    assert not result.returncode,result.stderr
    sums={f:sha(p/'b'/f) for f in ('pooled.json','summary.csv')}
    assert all(sha(a/f)==h for f,h in sums.items())
    fail=check('bad')
    assert fail.returncode and 'moves.csv' in fail.stderr and 'ValueError' in fail.stderr
    with Path(sys.argv[1]).open('x') as f:json.dump(dict(input=sha(src),verified=sums,rejected=fail.stderr.splitlines()[-1]),f,indent=2)
