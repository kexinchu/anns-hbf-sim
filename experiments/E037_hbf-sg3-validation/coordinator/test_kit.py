"""Smoke-test the distributable subset in isolation and fail on corrupted receipts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
with TemporaryDirectory() as tmp:
    with ZipFile(HERE/'e037-read-checks.zip') as z:
        assert all(x.startswith('E037/') and '..' not in Path(x).parts for x in z.namelist())
        assert not z.testzip()
        z.extractall(tmp)
    folder=Path(tmp)/'E037'
    hashes=(folder/'SHA256SUMS').read_text().splitlines()
    for line in hashes:
        checksum,name=line.split('  ',1)
        assert sha256((folder/name).read_bytes()).hexdigest()==checksum
    print(len(hashes),'digests matched')
    def verify(script='check.py'):
        return subprocess.run([sys.executable,'-B','-S','coordinator/'+script],cwd=folder,capture_output=True)
    for script,target in [('check.py','headline.json'),('figure.py','comparison.svg')]:
        out=verify(script)
        assert out.returncode==0 and out.stdout==(HERE/target).read_bytes(),out.stderr
        print(target,'matched')
    # Only mutate the temporary extracted copy.
    root=folder/'results/cold32-001/raw'
    receipt=root/'cases.jsonl'
    rows=list(map(json.loads,receipt.read_bytes().splitlines()))
    row=next(r for r in rows if r['name']=='cold-192-32')
    p=root/'cold-192-32.jsonl.gz'
    cfg,summary=map(json.loads,gzip.decompress(p.read_bytes()).splitlines())
    summary['useful_bytes']+=4096
    data=(json.dumps(cfg)+'\n'+json.dumps(summary)+'\n').encode()
    p.write_bytes(gzip.compress(data))
    assert verify().returncode!=0
    row['output_sha256']=sha256(data).hexdigest()
    receipt.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert verify().returncode!=0
    print('Corrupted output rejected, including after its case digest was recomputed')
