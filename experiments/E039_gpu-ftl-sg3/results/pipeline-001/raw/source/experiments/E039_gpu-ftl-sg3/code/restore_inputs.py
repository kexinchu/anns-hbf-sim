"""Restore exact CUDA commands and their fee schedule from compact tracked data."""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
from record import ROOT,E,rel,sha
sys.path.insert(0,str(E/'gpu'))
from restore import recover

def recover_input(mode,target):
    rid={'resident':'matrix-001','residual':'residual-001','stable':'stable-001'}[mode]
    gpu=E/'gpu'/('stable-001' if mode=='stable' else 'device-001')
    bundle=E/'analysis/result-001/ledgers.zip'
    attestation=json.loads((bundle.parent/'pooled.json').read_text())
    if sha(bundle)!=attestation['sha256']:raise ValueError('archive checksum')
    with ZipFile(bundle) as z:
        run=E/'results'/rid
        m=json.loads(z.read(rel(run/'run.json')))
        def verified(name):
            key=rel(run/'raw'/name)
            data=z.read(key)
            if hashlib.sha256(data).hexdigest()!=m['raw_sha256'][key]:raise ValueError(key)
            return data
        info=json.loads(verified('inputs.json'))
        fees=verified('input/fees.csv')
        if info['mode']!=mode or info['gpu']!=sha(gpu/'summary.json') or info['fees']!=hashlib.sha256(fees).hexdigest():
            raise ValueError('producer or policy mismatch')
    hashes=recover(gpu,target)
    for name,digest in hashes.items():
        if digest!=m['raw_sha256'][rel(run/'raw/input'/name)]:raise ValueError('SQ mismatch')
    with (target/'fees.csv').open('xb') as f:f.write(fees)
    return info

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('usage: restore_inputs.py resident|stable|residual NEW_INPUT_DIR')
    print(json.dumps(recover_input(sys.argv[1],Path(sys.argv[2])),indent=2))
