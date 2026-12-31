"""Read-only cost and queue inventory. No CUDA kernels or service simulation."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / 'experiments/E038_anns-sg3-replay'
C = json.loads((E/'input/contract.json').read_bytes())
OLD = Path(C['source_tree'])
DENSE = 'experiments/E036_locality-service/results'
HASHES = {}
T = C['ticks_per_ms']


def archived(tree, directory, name):
    run = tree / directory
    meta = json.loads((run/'run.json').read_bytes())
    p = run / 'raw' / name
    with p.open('rb') as fd:
        sha = hashlib.file_digest(fd,'sha256').hexdigest()
    rel = str(p.relative_to(tree))
    assert meta['status']=='completed' and meta['exit_code']==0
    assert sha==meta['raw_sha256'][rel], rel
    HASHES[('2b70/' if tree==OLD else 'local/')+rel] = sha
    return p


def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def old(run,name):
    return archived(OLD, DENSE+'/'+run, name)


def local(name):
    return archived(ROOT,'experiments/E038_anns-sg3-replay/results/input-001',name)


def charge(run, fields):
    records = defaultdict(list)
    for r in table(old(run,'cost.csv')):
        event = float(r['ms'])
        records[tuple(r[k] for k in fields)].append((event,max(0.,float(r['wall_ms'])-event)))
    return {key:median(a[0] for a in values)*14.56128/67 + median(a[1] for a in values)
            for key,values in records.items()}


def ticks(ms):
    return math.floor(ms*T+0.5)


def main():
    route = charge('host-routegemm-002', ['split','b'])
    build = charge('host-front-001', ['b','mode','j','stage'])
    tile = charge('host-tilegraph-001', ['batch','mode','part','width'])
    base = {int(r['b']):r for r in table(old('design-l2range-001','batches.csv'))
            if r['key'] in ('plain_w16384_0','plain_w16384_1')}
    residual = {int(r['j']):r for r in table(archived(ROOT,
        'experiments/E021_software-feed/results/confirm-001','calibration.csv')) if r['mode']=='span'}
    with np.load(archived(ROOT,'experiments/E018_streaming-slots/results/sim-001','pieces.npz'),
                 allow_pickle=False) as z:
        pieces = {int(r[0]):r for r in z['geometric_64_4096']}
    fees = table(local('fees.csv'))
    assert len(fees)==64 and len(base)==len(residual)==32
    result = []
    with np.load(local('sq.npz'),allow_pickle=False) as sq:
        for rep in range(2):
            means = defaultdict(list)
            n = records = multichannel = channel_segments = 0
            for k in range(16):
                b = 16*rep+k
                vectors = [sq[f'sq-{b:02}-{j}'] for j in (0,1)]
                assert all(a.shape[1]==4 and a.dtype.itemsize==4 for a in vectors)
                segments = sum(map(len,vectors))
                chunks = fees[2*b:2*b+2]
                setup = float(residual[b]['unscaled_ms'])+.010
                assert abs(setup-float(base[b]['admit_ms']))<1e-10
                cq = pieces[int(residual[b]['i'])]
                front = dict(admit=setup,gemm=route['p'+str(rep),str(k)],
                             ranges=build[str(b),'plain','-1','front'],
                             tiles=sum(tile[str(b),'plain',str(j),'100'] for j in (0,1)),
                             descriptor_control=64*segments/256e6)
                assert ticks(sum(front.values()))==int(chunks[0]['front_ticks']) and not int(chunks[1]['front_ticks'])
                for key,val in front.items():
                    means[key].append(val*1000)
                for j,(v,bill) in enumerate(zip(vectors,chunks)):
                    assert (rep,k,j)==tuple(int(bill[x]) for x in ('rep','batch','group'))
                    widths = v[:,1].astype('i8')
                    count = int(widths.sum())
                    assert np.all((widths>=1)&(widths<=100)) and count==int(bill['pages'])
                    assert ticks(cq[6]/cq[5]*count)==int(bill['pre_ticks'])
                    assert ticks(cq[9]*j)==int(bill['post_ticks'])
                    multichannel+=int((widths>1).sum())
                    channel_segments+=int(np.minimum(widths,16).sum())
                    n+=count
                records+=segments
                for key in ('pre','post','front'):
                    means[key].append(sum(int(row[key+'_ticks']) for row in chunks)/T*1000)
            assert n==C['pages_per_pass'] and records==242413
            stats = json.loads(archived(ROOT,'experiments/E038_anns-sg3-replay/results/matrix-001',
                                        f'plane-2-r{rep}/stats.json').read_bytes())
            assert stats['delivered']==n and stats['drained']
            window=stats['wall_ticks']/T
            frequency=C['target_qps_per_pass']/(16*64)
            result.append(dict(rep=rep,pages=n,descriptors=records,pages_per_descriptor=n/records,
                               descriptors_crossing_channels=multichannel,
                               segments_if_split_per_descriptor_per_channel=channel_segments,
                               required_per_second=dict(whole_pages=n*frequency,range_records=records*frequency),
                               delta_to_38k_us_per_batch=(window-1024000/C['target_qps_per_pass'])*1000/16,
                               us_per_batch={k:mean(v) for k,v in means.items()}))
    mapping = {str(width):512*2**30//4096*width for width in (4,8)}
    print(json.dumps(dict(checked_batches=32,checked_groups=64,passes=result,
        page_table_bytes_at_512_GiB=mapping,inputs=HASHES),indent=2,sort_keys=True))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    main()
