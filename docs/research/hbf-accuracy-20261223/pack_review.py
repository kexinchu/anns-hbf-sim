"""Create an offline reviewer copy without altering any experimental record."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

EXPERIMENT = Path(__file__).resolve().parents[3]/'experiments/E036_detailed-hbf-p0'
VERIFY = EXPERIMENT/'verification'
README = """# E036 | Offline evidence check

Run `python3 -B -S check.py` from the extracted E036 folder using Python 3.11
or newer. The check reads local files only. No GPU, simulator executable,
third-party packages or network access are required.

The checks reconstruct read and response order, bank exclusion, Core transfers,
sector identity, credit and egress occupancy, and completion from the final 44
independent test cases. They exercise eight in-memory corruptions and verify a
separate 16,384-command saturation run. The two earlier review rounds are
preserved as records. The first caught an acceptance event logged too late.
The second used an incorrect LRU expectation for a FIFO cache. Only the final
round and the saturation run are counted as passing cases.

The check also recalculates 324 necessary bounds from two archived sets of
workload counts. Open figures/necessary-region.svg for a selected slice.
The calculation assumes one cold sense per page range and bank occupancy
through a 4 KiB transfer. The original 31,143,678 descriptors and the large
20,000-page event logs remain in the research workspace. The portable check
does not reconstruct those inputs, rerun the simulator or establish an error
bound for any physical HBF device.

The input TSVs, output event streams, error logs and returned values are
byte-for-byte copies. Only the executable location in argv.json and the full
test's environment.json is shortened. Each affected round keeps the original
hash manifest as source-checksums.sha256 alongside the package-local manifest.
The executable SHA-256 remains available in the run metadata.
"""
CHECK = '''"""Standard-library, read-only event and workload check."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
for row in (here/'SHA256SUMS').read_text().splitlines():
    digest, name = row.split('  ', 1)
    if hashlib.sha256((here/name).read_bytes()).hexdigest() != digest:
        raise ValueError('Package file changed: ' + name)
sys.path.insert(0, str(here/'verification'))
import recheck
import necessary
recheck.check_replay(small=True)
actual = necessary.check_table()
if actual != json.loads((here/'verification/necessary.json').read_text()):
    raise ValueError('Resource bounds differ from archived independent check')
print('Verified 324 conditional resource bounds from 34 archived load groups')
'''


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def package():
    selected = ['analysis/bounds.csv', 'configs/loads.json', 'figures/necessary-region.svg',
                'figures/region.py', 'verification/necessary.json', 'verification/original.json']
    selected += ['verification/'+name+'.py' for name in
                 ('exercise', 'independent', 'matrix', 'necessary', 'window', 'recheck')]
    for folder in ['first', 'second', 'third', 'full']:
        selected.extend(p.relative_to(EXPERIMENT).as_posix() for p in (VERIFY/folder).rglob('*')
                        if p.is_file() and '__pycache__' not in p.parts)
    data = {'README.md': README.encode(), 'check.py': CHECK.encode()}
    for name in sorted(selected):
        path = EXPERIMENT/name
        if path.is_symlink():
            raise ValueError(name)
        blob = path.read_bytes()
        if path.name in ('argv.json','environment.json'):
            obj = json.loads(blob)
            argv = obj if isinstance(obj, list) else obj['argv']
            if Path(argv[0]).name != 'hbf_detailed_read':
                raise ValueError('unexpected binary')
            argv[0] = 'hbf_detailed_read'
            blob = (json.dumps(obj,indent=2)+'\n').encode()
        if b'/home/' in blob or b'/Users/' in blob:
            raise ValueError('unexpected user path: '+name)
        data[name] = blob
    for folder in ['first','second','third']:
        prefix = 'verification/'+folder+'/'
        original = data[prefix+'checksums.sha256']
        local = []
        for row in original.decode().splitlines():
            digest, item = row.split('  ',1)
            if sha((EXPERIMENT/prefix/item).read_bytes()) != digest:
                raise ValueError('source record changed: '+item)
            local.append(sha(data[prefix+item])+'  '+item+'\n')
        data[prefix+'source-checksums.sha256'] = original
        data[prefix+'checksums.sha256'] = ''.join(local).encode()
    data['SHA256SUMS'] = ''.join(sha(blob)+'  '+name+'\n' for name,blob in sorted(data.items())).encode()
    return data


if __name__ == '__main__':
    files = package()
    with zipfile.ZipFile(sys.argv[1], 'x') as out:
        for name, blob in sorted(files.items()):
            out.writestr(zipfile.ZipInfo('E036/'+name), blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
