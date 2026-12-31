"""T151. Rebuild scheduling invariants from the read-only E039 per-group output."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
BASE = E / 'results'
STORE = Path('/data/anns-hbf-e039-order')
BILLS = STORE / 'order-clock-001/list_fp32'
N = 11559448
TPS = 3_000_000_000_000


def load(f):
    return json.loads(f.read_text())


def digest(f):
    with Path(f).open('rb') as fd:
        return hashlib.file_digest(fd, 'sha256').hexdigest()


def archive(f):
    run = f.relative_to(BASE).parts[0]
    m = load(BASE / run / 'run.json')
    assert m['status'] == 'completed' and not m['exit_code']
    assert m['raw_sha256'][str(f.relative_to(ROOT))] == digest(f)
    return f


def rows(f):
    with f.open() as fp:
        return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(fp)]


def check_inputs(run, partial):
    raw = BASE / run / 'raw'
    rec = load(raw.parent / 'run.json')
    assert rec['environment']['lock'] == '/tmp/anns-hbf-e031-cpu.lock'
    assert rec['environment']['cpu_threads'] == 2
    if not partial:
        assert rec['status'] == 'completed' and not rec['exit_code']
        for f,h in rec['raw_sha256'].items():
            assert digest(ROOT / f) == h
    assert (raw / 'protocol.md').read_bytes() == (E / 'configs/pipeline.md').read_bytes()
    build = load(raw / 'build.json')
    for f,h in build['hashes'].items():
        assert digest(f) == h, f
    src = BASE / 'stable-001/raw/source/src'
    original = archive(src / 'anns_sg3_replay.cpp').read_text().splitlines()
    for f in src.glob('*.hpp'):
        archive(f)
    # Undo the tested scheduling substitutions. All remaining lines must match.
    lines = (raw / 'scheduler.cpp').read_text().splitlines()
    extra = [l.strip() for l in lines if 'E039_' in l or '"invalid policy"' in l or 'groups==1 && issue' in l]
    assert extra == [
        'const U batches = std::stoul(std::getenv("E039_BATCHES"));',
        'const U groups = std::stoul(std::getenv("E039_GROUPS"));',
        'require((batches==1 || batches==2) && (groups==1 || groups==2),"invalid policy");',
        'if(groups==1 && issue)base=std::max(base,release_at[(issue-1)%2]);']
    assert sum(l.count('finished+batches') for l in lines) == 3
    assert sum(l.count('slots<groups') for l in lines) == 1
    assert original == [l.replace('finished+batches','finished+2').replace('slots<groups','slots<2')
                        for l in lines if l.strip() not in extra]
    hashes = load(archive(BASE / 'order-gpu-001/raw/checks.json'))['outputs']
    for rep in range(2):
        cmd = (BILLS / f'commands{rep}.bin').resolve()
        assert cmd.stat().st_size == N*16 and digest(cmd) == hashes[str(cmd)]
    fees = archive(BASE / 'order-clock-001/raw/list_fp32/fees.csv')
    assert digest(fees) == digest(BILLS/'fees.csv')
    print('PASS input and source fingerprints, group pricing and scheduling changes')
    return rows(fees)


def audit(run, w, s, rep, fees):
    name = f'w{w}s{s}-r{rep}'
    path = BASE / run / 'raw' / name
    ext = STORE / run / name
    receipt = load(path / 'receipt.json')
    assert not receipt['rc'] and receipt['env'] == {'E039_BATCHES':str(w),'E039_GROUPS':str(s)}
    assert receipt['command'] == [str(STORE / run / 'scheduler'),'--gpu-sq',str(BILLS),str(rep),'2','0',str(ext)]
    assert receipt['hashes'] == {f.name:digest(f) for f in ext.iterdir()}
    for f in ('groups.csv','stats.json'):
        assert digest(path / f) == digest(ext / f)
    if w == 2:
        baseline = load(archive(BASE / f'order-clock-001/raw/list_fp32/r{rep}/receipt.json'))
        assert receipt['hashes'] == {Path(k).name:h for k,h in baseline['outputs'].items()}
    m = load(path / 'stats.json')
    assert (m['rep'],m['tr_us'],m['strict'],m['prefix']) == (rep,2,0,0)
    assert m['gpu_sq'] and m['drained'] and not m['live_bridge']
    assert m['pages'] == m['cq_retired'] == m['delivered'] == m['senses'] == N
    assert m['peak_slots'] == s and m['peak_qd'] <= 20000 and m['peak_port'] <= 128
    assert m['rx_ticks'] == 4096*N and m['cache_hits'] == 0
    ack = np.memmap(ext/'ack.u32', '<u4', 'r')
    assert len(ack)==N and ack.max()<N and np.all(np.bincount(ack)==1)
    assert np.all(ack < np.arange(N,dtype='u4')+20000)
    fees = [f for f in fees if f['rep']==rep]
    bells = rows(ext / 'bells.csv')
    g = rows(path / 'groups.csv')
    assert len(fees)==len(g)==32 and len(bells)==m['bells']==45163
    lat = []
    costs = np.zeros(6, dtype=np.int64)
    intervals = [(v['front'],v['publish'],0) for v in g[::2]]
    intervals += [(v['start']-v['wait'],v['end'],1) for v in g]
    edge = 0
    for a,b,_ in sorted(intervals):
        assert a == edge and b > a
        edge = b
    assert edge == m['wall_ticks']
    assert sum(g[k]['first']<g[k-1]['end'] for k in range(1,32,2)) == (16 if s==2 else 0)
    assert sum(g[k]['first']<g[k-1]['end'] for k in range(2,32,2)) == (15 if w==2 else 0)
    ordinal = bn = previous = consumed = 0
    for i,(x,f) in enumerate(zip(g,fees)):
        b,j=divmod(i,2)
        assert (x['batch'],x['group'])==(f['batch'],f['group'])==(b,j)
        assert x['pages']==f['pages']
        assert x['admit']==(g[2*(b-w)+1]['end'] if b>=w else 0)
        assert x['admit']<=x['front']<=x['publish']<=x['first']<x['last']<x['ready']<=x['start']
        assert x['publish']-x['front']==fees[2*b]['front_ticks']
        assert all(x[k]==g[2*b][k] for k in ('admit','front','publish'))
        if w==1: assert x['front']==x['admit']
        # A serial group must wait for its immediate predecessor. Two slots
        # let the next SQ publish once its own slot has been released.
        gate=max(x['publish'],g[i-s]['end'] if i>=s else 0,bells[bn-1]['visible_ticks'] if bn else 0)
        visible=gate+f['publish_ticks']
        for a in range(0,x['pages'],256):
            r=bells[bn]
            assert (r['epoch'],r['first_ordinal'],r['count'],r['visible_ticks'])==(
                    i+1,ordinal+a,min(256,x['pages']-a),visible)
            tick=r['consume_ticks']
            assert tick>=visible and consumed<tick<=x['last']
            if a==0: assert tick==x['first']
            consumed=tick
            bn+=1
        assert x['slots']<=s and x['live']<=20000
        assert x['slots']==sum(a['first'] <= x['end'] <= a['end'] for a in g)
        assert x['start']==max(x['start']-x['wait'],x['ready'])
        if w==1 and j==1:
            assert x['overlap']==0 and x['live']==0
        if s==1:
            assert x['overlap']==x['live']==0
            assert x['slots']==1 and x['start']==x['ready']
            assert x['first']==visible
        if i%s==s-1 or i==31:
            if w==1:
                lo=sum(r['pages'] for r in g[:i+1-s])
                segment=ack[lo:ordinal+x['pages']]
                assert segment.min()>=lo and segment.max()<ordinal+x['pages']
        if j: lat.append(x['end']-x['admit'])
        assert x['core']-x['start']==f['pre_ticks'] and x['end']-x['done']==f['post_ticks']
        free,busy=f['free_ticks'],f['busy_ticks']
        loss=(2*x['overlap']*(busy-free)+busy)//(2*busy)
        assert x['done']-x['core']==free+loss
        costs += [f['front_ticks'],f['pre_ticks'],free,loss,f['post_ticks'],x['wait']]
        previous=x['end']
        ordinal+=x['pages']
    assert bn==len(bells) and ordinal==N and previous==m['wall_ticks']==sum(costs)
    print(name, 'QPS/mean/p99',1024*TPS/previous,np.mean(lat)*1000/TPS,max(lat)*1000/TPS,
          'costs ms', costs*1000/TPS)
    return previous,lat,costs


if __name__=='__main__':
    assert __debug__
    name=sys.argv[1] if len(sys.argv)>1 else 'pipeline-001'
    partial='--partial' in sys.argv
    fees=check_inputs(name,partial)
    for w,s in ((1,1),(1,2),(2,2)):
        if partial and any(not (BASE/name/f'raw/w{w}s{s}-r{r}/stats.json').exists() for r in range(2)):
            continue
        out=[audit(name,w,s,r,fees) for r in range(2)]
        wall=sum(v[0] for v in out)
        lats=out[0][1]+out[1][1]
        print('pooled',w,s,2048*TPS/wall,np.mean(lats)*1000/TPS,max(lats)*1000/TPS,
              'us/batch',sum(v[2] for v in out)*1e6/(32*TPS))
