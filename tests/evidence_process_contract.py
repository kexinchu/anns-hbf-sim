"""Real processes verify successful, failed and partial-timeout evidence."""
import gzip,json,pathlib,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from evidence_process import capture
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    for name,code in [('success',0),('nonzero',7)]:
        prefix=root/name
        r=capture([sys.executable,'-c',f'import sys; print("out"); print("err",file=sys.stderr); sys.exit({code})'],prefix,text=True,timeout=10)
        assert r.returncode==code
        assert gzip.decompress(prefix.with_suffix('.stdout.gz').read_bytes())==b'out\n'
        assert prefix.with_suffix('.stderr.txt').read_bytes()==b'err\n'
        s=json.loads(prefix.with_suffix('.status.json').read_text());assert type(s['exit']) is int and s['exit']==code and not s['timed_out'] and not s['running']
        saved={p.name:p.read_bytes() for p in root.glob(name+'.*')}
        try:capture([sys.executable,'-c','raise Exception()'],prefix,timeout=10)
        except FileExistsError:pass
        else:raise AssertionError('existing evidence overwritten')
        assert saved=={p.name:p.read_bytes() for p in root.glob(name+'.*')}
    prefix=root/'timeout'
    try:capture([sys.executable,'-c','import time,sys; print("partial",flush=True); print("partial-error",file=sys.stderr,flush=True); time.sleep(60)'],prefix,timeout=1,text=True)
    except subprocess.TimeoutExpired:pass
    else:raise AssertionError('timeout swallowed')
    assert gzip.decompress(prefix.with_suffix('.stdout.gz').read_bytes())==b'partial\n'
    assert prefix.with_suffix('.stderr.txt').read_bytes()==b'partial-error\n'
    s=json.loads(prefix.with_suffix('.status.json').read_text());assert s['exit'] is None and s['timed_out'] is True and not s['running']
    prefix=root/'checked-failure'
    try:capture([sys.executable,'-c','import sys; print("checked",flush=True); sys.exit(9)'],prefix,timeout=10,check=True)
    except subprocess.CalledProcessError:pass
    else:raise AssertionError('checked failure swallowed')
    assert json.loads(prefix.with_suffix('.status.json').read_text())['exit']==9
    assert gzip.decompress(prefix.with_suffix('.stdout.gz').read_bytes())==b'checked\n'
    prefix=root/'missing'
    try:capture([str(root/'nonexistent-executable')],prefix,timeout=1)
    except FileNotFoundError:pass
    else:raise AssertionError('launch failure swallowed')
    s=json.loads(prefix.with_suffix('.status.json').read_text());assert s['exit'] is None and s['launch_error']=='FileNotFoundError' and not s['running']
    assert gzip.decompress(prefix.with_suffix('.stdout.gz').read_bytes())==b''
print('PASS: real success/nonzero/checked failure/timeout/launch failure; partial streams retained; two overwrite attempts rejected')
