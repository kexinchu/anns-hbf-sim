"""Decode two actual B64 prefixes. Only the original addresses and counts are used."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE.parent/'E032_ocp-bank-submit/results'
COMMANDS = SOURCE/'scores-bounded-001/raw/commands.bin'
BATCHES = SOURCE/'replay-confirm-001/raw/batches.csv'
SHA = '59f23e79dc143eeb3ddb661e84594d18909763754b792ff33d25d20b56409366'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(out):
    assert digest(COMMANDS) == SHA
    with BATCHES.open() as f:
        batches = list(csv.DictReader(f))[:32]
    lengths = [int(x['pages']) for x in batches]
    assert [int(x['batch']) for x in batches] == list(range(32))
    assert sum(lengths)*8 == COMMANDS.stat().st_size
    assert lengths[0] == 954440
    manifest = dict(source=str(COMMANDS.relative_to(HERE.parents[1])), sha256=SHA,
                    batches_source=str(BATCHES.relative_to(HERE.parents[1])),
                    batches_sha256=digest(BATCHES), batch_rows=lengths, windows={})
    with COMMANDS.open('rb') as f:
        for name, start in [('prefix',0),('holdout',lengths[0])]:
            f.seek(start*8)
            src = f.read(64*8)
            rows = [(x//64*16+(z&15),x%64,(z>>4)*16) for x,z in struct.iter_unpack('<II',src)]
            assert len(rows) == 64 and all(0 < n <= 64-i and not i%16 for p,i,n in rows)
            data = ''.join('%d\t%d\t%d\n' % r for r in rows).encode()
            with (out/(name+'.tsv')).open('xb') as dst:
                dst.write(data)
            manifest['windows'][name] = dict(first_record=start,records=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                wire_sha256=hashlib.sha256(src).hexdigest(),useful_bytes=64*sum(r[2] for r in rows))
    with (out/'inputs.json').open('x') as f:
        json.dump(manifest,f,indent=2)
        f.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
