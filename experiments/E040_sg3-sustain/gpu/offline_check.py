"""Test standalone verification and an altered cost ledger in isolation."""
import zipfile,json,subprocess,sys,tempfile
from pathlib import Path

a=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('enable assertions')
with tempfile.TemporaryDirectory() as td:
    d=Path(td)
    for f in ['receipts.py','receipts-002.zip']:(d/f).write_bytes((a/f).read_bytes())
    cmd=[sys.executable,'-B','-S','receipts.py']
    assert subprocess.check_output(cmd+['receipts-002.zip'],cwd=d)==(a/'receipts-002.json').read_bytes()
    with zipfile.ZipFile(d/'receipts-002.zip') as src,zipfile.ZipFile(d/'altered.zip','x') as out:
        for name in src.namelist():
            q=src.read(name)
            if name.endswith('gpu-002/raw/cost.csv'):q+=b'\n'
            out.writestr(name,q)
    err=subprocess.run(cmd+['altered.zip'],capture_output=True,cwd=d)
    assert err.returncode and b'cost.csv' in err.stderr
    print(json.dumps(dict(standalone=True,rejected=err.stderr.decode().splitlines()[-1]),indent=2))
