"""E038 independent offline review. Reads historical data, never loads archive code."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
CURRENT = HERE.parents[2]
ROOT = Path('/home/kexin/.codex/worktrees/2b70/anns-hbf-sim')
E = 'experiments/E036_locality-service/results'
G, T = 524288, 3000000000


def sha(file):
    with open(file, 'rb') as fd:
        return hashlib.file_digest(fd, 'sha256').hexdigest()


def rows(file):
    with open(file, newline='') as f:
        return list(csv.DictReader(f))


def tt(ms):
    assert ms >= 0
    return math.floor(ms*T+0.5)


def price(file, attrs):
    samples = defaultdict(list)
    for row in rows(file):
        key = tuple(row[x] for x in attrs)
        v = float(row['ms'])
        samples[key].append((v, max(float(row['wall_ms']) - v, 0.)))
    return {k: median(zip0)/(67/14.56128)+median(zip1)
            for k, v in samples.items() for zip0, zip1 in [zip(*v)]}


def main(source, current):
    record = {}
    def checked(name):
        full = source/E/name.replace('/', '/raw/', 1)
        meta = json.loads((full.parent.parent/'run.json').read_text())
        assert meta['status'] == 'completed' and meta['exit_code'] == 0
        digest = sha(full)
        assert meta['raw_sha256'][str(full.relative_to(source))] == digest
        record[name] = digest
        return full

    def old(f):
        return checked('host-gemmclock-001/'+f)

    inputs = json.loads(old('inputs.json').read_text())
    for f, dig in inputs.items():
        path = Path(f).relative_to(ROOT/E)
        assert path.parts[1] == 'raw' and len(path.parts) == 3
        assert sha(checked(path.parts[0]+'/'+path.name)) == dig
    front = np.load(checked('host-front-001/segments.npz'))
    charges = np.load(checked('design-l2range-001/fees.npz'))
    scores = np.load(checked('host-rangescore-001/answers.npz'))
    truth_path = CURRENT/'build/laion-ivf/scale/data/30m.gt.npy'
    gt = np.load(truth_path)[256:1280]
    origins = [np.load(checked(f'{r}/ranks.npz')) for r in ('host-route-half-002','host-routegemm-002')]
    for key in ('cal','p0','p1'):
        assert np.array_equal(origins[0][key][:,:93],origins[1][key][:,:93])
        assert np.array_equal(origins[0][key+'_seed'],origins[1][key+'_seed'])
    prices = [price(checked(r+'/cost.csv'), ('split','b')) for r in ('host-route-half-002','host-routegemm-002')]
    tile = price(checked('host-tilegraph-001/cost.csv'), ('batch','mode','part','width'))
    acct = {int(r['b']):r for r in rows(checked('host-front-001/checks.csv')) if r['mode']=='plain'}
    anscheck = {int(r['b']):r for r in rows(checked('host-rangescore-001/checks.csv')) if r['mode']=='plain'}
    extra = {(r['key'],int(r['b'])):r for r in rows(old('batches.csv'))}
    summary = {r['key']:r for r in rows(old('summary.csv'))}
    timeline = np.load(old('timeline.npz'))
    sq = np.load(current/'sq.npz')
    workbook = rows(current/'fees.csv')
    assert len(workbook) == 64 and len(sq.files) == 64
    allkeys = hashlib.sha256()
    passes = []
    for rep in range(2):
        prefix = f'plain_w16384_{rep}'
        key = f'plain_w16384_100_{rep}'
        log, m, w = timeline[key], charges[prefix+'_meta'], charges[prefix+'_work']
        assert log.shape==(32,26) and np.all(m[:,5:7]==0)
        page = np.memmap(current/f'pages{rep}.u32','<u4','r')
        dest = np.memmap(current/f'dest{rep}.u32','<u4','r')
        seen = np.zeros(9375000, dtype=bool)
        offset = nhit = fixed = free = gpu_busy = useful = active = tiles = 0
        lambdas, latencies, gpu, bytes_per_batch = [], [], [], []
        for i in range(16):
            b = 16*rep+i
            canon = front[f'plain_{b}'].astype('i8')
            start, size, head, place = canon.T
            assert np.all(size>0) and np.array_equal(place, size.cumsum()-size)
            assert np.all(start[1:] >= (start+size)[:-1])
            n = int(size.sum())
            assert G<n<=2*G and tuple(m[i,[0,1,2,3,9]])==(b,n,4*n,offset,2*i)
            assert (acct[b]['p'], acct[b]['s'], int(acct[b]['pages'])) == ('93','38',n)
            useful += 1024*int(acct[b]['unique'])
            active += 1024*int(acct[b]['active_rows'])
            keys = scores[f'plain{b:02}']
            assert hashlib.sha256(keys.tobytes()).hexdigest()==anscheck[b]['exact_keys_sha']
            allkeys.update(keys.tobytes())
            ids = keys.astype('u4')
            assert ids.shape==(64,10) and np.all(np.diff(np.sort(ids).astype('i8'))>0)
            hits = int((ids[:,:,None]==gt[64*i:64*(i+1),None,:]).any(axis=-1).sum())
            assert hits==int(anscheck[b]['hits'])
            nhit += hits
            raw = np.load(checked(f'host-tilegraph-001/sq-{b:02}.npz'))
            commands = [raw[f'plain_{j}_100'] for j in (0,1)]
            nt = sum(map(len,commands))
            tiles += nt
            routing = (f'p{rep}',str(i))
            dx = sum(tile[str(b),'plain',str(j),'100'] for j in (0,1))
            dx += (nt-len(canon))*64/256e6
            dx += prices[1][routing]-prices[0][routing]
            assert abs(dx-float(extra[key,b]['extra_ms']))<1e-14
            age = tt(m[i,4]+dx)
            fixed += age
            for j, cmd in enumerate(commands):
                assert np.array_equal(sq[f'sq-{b:02}-{j}'],cmd)
                a, count, h, d = cmd.astype('i8').T
                assert np.all((count>0)&(a//100==(a+count-1)//100))
                # Verify interval partition against unsplit GPU plan; no exporter logic.
                lo, hi = j*G, min(n,(j+1)*G)
                order = np.argsort(d)
                assert np.array_equal(d[order],lo+np.cumsum(count[order])-count[order]) and count.sum()==hi-lo
                cid = np.searchsorted(place,d,side='right')-1
                assert np.array_equal(head[cid],h) and np.all(d+count<=place[cid]+size[cid])
                assert np.array_equal(start[cid]+d-place[cid],a)
                sl = slice(offset+lo,offset+hi)
                idx = np.concatenate(([0],count.cumsum()[:-1]))
                for vals, actual in ((a, page[sl]), (d, dest[sl])):
                    assert np.array_equal(actual[idx],vals)
                    continuation = np.diff(actual.astype('i8'))!=1
                    continuation[idx[1:]-1]=False
                    assert not continuation.any()
                seen[page[sl]] = True
                z = log[2*i+j]
                assert tuple(z[[0,1,14,15]])==(b,j,hi-lo,4*(hi-lo))
                t = [tt(x) for x in z[2:13]]
                admit, begin, sent, first, ready, run, core, done, release, wait, contention = t
                assert admit<=begin<=sent<=first<=ready<=run<=core<=done<=release
                assert admit==(0 if i<2 else tt(log[2*i-3,10]))
                if j==0:
                    assert age==sent-begin
                    gpu.append((begin,sent))
                else:
                    assert run>=tt(log[2*i,10])
                    latencies.append((release-admit)/T)
                    assert abs(latencies[-1]-float(extra[key,b]['lat_ms']))<1e-12
                gpu.append((run,release))
                r = w[2*i+j]
                pre, sf, sb, post = map(tt,(r[0]+r[3],r[1],r[4],r[2]))
                sb = max(sf,sb)
                assert (pre,sf,sb,post)==(core-run,tt(z[16]),tt(z[17]),release-done)
                assert sf+contention==done-core and done-core<=sb+1
                assert tuple(map(int,workbook[2*b+j].values()))==(rep,i,j,hi-lo,age if not j else 0,pre,sf,sb,post)
                fixed += pre+post
                free += sf
                gpu_busy += contention
                lambdas.append(1-sf/sb)
            bytes_per_batch.append(n*4096)
            offset += n
        assert offset==len(page)==len(dest) and nhit==int(summary[key]['hits'])==9742
        gpu.sort()
        assert all(y<=a for (_,y),(a,_) in zip(gpu,gpu[1:]))
        wall=gpu[-1][1]
        assert gpu[0][0]==0 and wall==tt(float(summary[key]['wall_ms']))
        idle=sum(a-y for (_,y),(a,_) in zip(gpu,gpu[1:]))
        assert fixed+free+gpu_busy+idle==wall
        for k, value in [('mean_ms',sum(latencies)/16),('p99_ms',max(latencies)),('qps',1024e3*T/wall)]:
            assert math.isclose(value,float(summary[key][k]),rel_tol=1e-14)
        # 1 tick = 1/3 ps. 4096 ticks for 4096 bytes at 3000 GB/s. Only the
        # core phase can incur the overlapping-receive penalty in this clock.
        rx = offset*4096
        bound = fixed+free+min(lambdas)*max(0,rx-fixed)-16
        first_only = np.flatnonzero(seen)
        result = dict(pass_id=rep,pages=offset,distinct=len(first_only),tiles=tiles,wire_B_per_q=sum(bytes_per_batch)/1024,
                      active_B_per_q=active/1024,useful_B_per_q=useful/1024,hits=nhit,recall=nhit/10240,
                      wire_TBps_at_38k=sum(bytes_per_batch)*38000/1024e12,wall_ms=wall/T,
                      qps=1024e3*T/wall,mean_ms=sum(latencies)/16,p99_ms=max(latencies),
                      front_pre_post_ms=fixed/T,free_ms=free/T,contention_ms=gpu_busy/T,idle_ms=idle/T,
                      min_loss=min(lambdas),gpu_free_qps_ceiling=1024e3*T/(fixed+free),
                      gpu_rx_qps_ceiling=1024e3*T/bound,page_sha=sha(current/f'pages{rep}.u32'),
                      dest_sha=sha(current/f'dest{rep}.u32'))
        for name, position in [('strict',256),('plane',2048)]:
            for domain, allpages in [('distinct',first_only),('request',page)]:
                binmax = int(np.bincount(allpages%position).max())
                result[name+'_'+domain] = dict(busiest=binmax, qps_2us=1024e6/(binmax*2),qps_2034ns=1024e6/(binmax*2.034))
        passes.append(result)
    return dict(source=str(source),historical_files_checked=len(record), historical_price_inputs=len(inputs),
                gt_sha=sha(truth_path),both_pass_key_sha=allkeys.hexdigest(),threshold_ms=1024e3/38000,
                exported_fees_sha=sha(current/'fees.csv'),exported_sq_sha=sha(current/'sq.npz'),passes=passes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--input',type=Path,default=HERE.parent/'results/input-001/raw')
    args=parser.parse_args()
    assert __debug__
    print(json.dumps(main(args.source,args.input),indent=2))
