"""Generate the independent read-only audit input. No timing from an experiment."""
import hashlib, json, random, sys
from pathlib import Path

def cases(seed):
    rng = random.Random(seed)
    def text(rows):
        return ''.join(f'{p} {a} {n}\n' for p,a,n in rows).encode()
    # Cold, asymmetric occupancy, each address occurs once.
    ch = (0,0,0,1,5,8,15)
    pool = sorted({local*16+c for local in range(384) for c in ch})
    rng.shuffle(pool)
    yield 'cold', text([(p,0,64) for p in pool[:513]])
    # All distinct across pages and mostly one channel, with repeated local bank index.
    repeated = [3+16*(7+16*i) for i in range(40)]
    rng.shuffle(repeated)
    yield 'group', text([(p,0,64) for p in repeated])
    # Fits a single two-entry cache. Test eviction and subpage return at QD=1.
    pages = [11+16*(9+128*i) for i in (0,1,0,1,2,0,2,1,0,2,3,3,1,2,1,0,0,1)]
    ranges = []
    for p in pages:
        n=rng.choice((1,2,3,16,25,32,63,64))
        ranges.append((p,rng.randint(0,64-n),n))
    yield 'fifo',text(ranges)
    # A fresh unbalanced mix of cold/hot same-page races.
    pages = [rng.choice(pool[:33]) for _ in range(93)]
    n = [rng.choice((1,2,8,16,32,63,64)) for _ in pages]
    yield 'race',text([(p,rng.randint(0,64-k),k) for p,k in zip(pages,n,strict=True)])
    yield 'last',text([(2**27-1,63,1)])
    yield 'oob',text([(2**27,0,1)])
    yield 'cross',text([(0,33,32)])

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    if len(sys.argv)==2:
        from datetime import datetime,timezone
        seed=int(sys.argv[1])
        out={'frozen_utc':datetime.now(timezone.utc).isoformat(), 'seed':seed,
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'files':{}}
        (base/'inputs').mkdir()
        for name,data in cases(seed):
            with (base/'inputs'/f'{name}.tsv').open('xb') as f:f.write(data)
            out['files'][name]={'rows':data.count(b'\n'),'sha256':hashlib.sha256(data).hexdigest()}
        with (base/'sealed.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    ref=json.loads((base/'sealed.json').read_text())
    assert ref['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for k,b in cases(ref['seed']):
        assert (base/'inputs'/f'{k}.tsv').read_bytes()==b
        assert ref['files'][k]=={'rows':b.count(b'\n'),'sha256':hashlib.sha256(b).hexdigest()}
    print(hashlib.sha256((base/'sealed.json').read_bytes()).hexdigest())
