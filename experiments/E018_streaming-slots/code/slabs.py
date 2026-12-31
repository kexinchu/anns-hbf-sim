"""Independent, cold HBF segments of the E016 unsplit request streams.

    python slabs.py FRESH_RAW_DIRECTORY --workers 2
    import slabs
    segments = slabs.load(raw, "geometric")[original_trace_row, 512]
    duration_ms = segments[0].ms
    occupied_ms = segments[0].occupied(elapsed_ms)

All timings are relative to a segment's first issue. The caller serializes HBF
segments and accounts for submission, scoring, slot lifetimes, and scheduling.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parents[1]
E16 = HERE.parent / 'E016_batch-flow'
E17 = HERE.parent / 'E017_accelerator-scaling'
GRID = HERE / 'configs/grid.json'
CFG = json.loads(GRID.read_text())
RUNS = {'geometric':'gpu-001', 'boundary':'edge-001'}
CLOCK = 3_000_000_000  # ticks per ms
WRITE = 4096           # full 4 KiB page, 3000 GB/s shared receiver
BIN = round(CLOCK * CFG['bin_us'] / 1000)
VERSION = 1


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Slab:
    """Duration in ms, number of pages, and cumulative busy ms at local time."""
    __slots__ = 'ms','n','_finish','_busy'

    def __init__(self, duration, n, busy):
        self.ms = duration/CLOCK
        self.n = n
        self._finish = duration
        self._busy = busy  # float64 memoryview in ms, including 0 and tail

    def occupied(self, ms):
        """Exact at bucket boundaries, linear inside, clamped outside [0,ms]."""
        if ms <= 0.:
            return 0.
        v = self._busy
        if ms >= self.ms:
            return v[-1]
        tick = float(ms)*CLOCK
        j = int(tick/BIN)
        if j >= len(v)-1:  # round-off at the exact final tick
            return v[-1]
        left = j*BIN
        width = self._finish-left if j == len(v)-2 else BIN
        return v[j] + (v[j+1]-v[j])*((tick-left)/width)


def load(raw, group):
    """Return dict[(E016 original trace row, chunk MiB)] -> list[Slab]."""
    if group not in RUNS:
        raise KeyError(group)
    raw = Path(raw)
    m = json.loads((raw/'slabs.json').read_text())
    check(m['version']==VERSION and m['ticks_per_ms']==CLOCK and m['bin_ticks']==BIN,
          'incompatible clock or bin size')
    check(m['group_order']==list(RUNS) and m['grid_sha256']==sha(GRID), 'grid mismatch')
    check(m['slabs_sha256']==sha(raw/'slabs.npz'), 'damaged slab archive')
    with np.load(raw/'slabs.npz',allow_pickle=False) as z:
        rows,refs,ends,counts,ptr = (z[x] for x in ('keys','refs','duration','pages','ptr'))
        busy = memoryview(z['busy'].astype('f8') / CLOCK).toreadonly()
    check(len(counts)==len(ends)==len(ptr)-1 and ptr[-1]==len(busy), 'invalid segment descriptors')
    objects = [Slab(int(t),int(n),busy[ptr[j]:ptr[j+1]]) for j,(t,n) in enumerate(zip(ends,counts))]
    code = list(RUNS).index(group)
    table = {}
    for src,i,mib,lo,n in rows.tolist():
        if src==code:
            table[i,mib]=[objects[h] for h in refs[lo:lo+n]]
    check(len(table)==m['groups'][group]['keys'], 'missing or duplicate trace keys')
    return table


def profile(ticks):
    """Receiver service in integer ticks at 0, regular edges, and exact end."""
    end = int(ticks[-1])
    edges = np.arange(0,end,BIN,dtype='i8')
    # edges never reaches end. At most one back-to-back write straddles each edge.
    i = np.searchsorted(ticks, edges, side='right')
    busy = np.empty(len(edges)+1,'i8')
    busy[:-1] = i*WRITE + np.maximum(0, edges + WRITE - ticks[i])
    busy[-1] = len(ticks)*WRITE  # may reach 2**31 for a 2048 MiB segment
    delta = np.diff(busy)
    check(busy[0]==0 and delta.min()>=0 and delta.max()<=BIN and delta[-1]<=end-edges[-1],
          'receiver occupancy violates service capacity')
    return busy


def stream(group, smoke):
    run = E16/'results'/RUNS[group]
    meta = json.loads((run/'run.json').read_text())
    check(meta['status']=='completed' and meta['exit_code']==0,'E016 run not completed')
    files = {}
    for name in ('trace.npz','pages.i32'):
        path = run/'raw'/name
        key = str(path.relative_to(HERE.parents[1]))
        files[key] = meta['raw_sha256'][key]
        if name!='pages.i32' or not smoke:
            check(sha(path)==files[key], f'input changed: {path}')
    with np.load(run/'raw/trace.npz',allow_pickle=False) as z:
        d = z['data']
        fields = z['columns'].tolist()
    nominal = d[:,fields.index('nominal') if 'nominal' in fields else fields.index('b')]
    check([fields[i] for i in (0,1,2,3,12,13,16,20)] ==
          ['rep','lo','b','split','first','n','hits','offset'], 'E016 schema changed')
    pages = np.memmap(run/'raw/pages.i32', dtype='<i4',mode='r')
    check(int(d[:,13].sum())==pages.size and np.array_equal(d[:,20],np.r_[0,np.cumsum(d[:-1,13])]),
          'incorrect page boundaries')
    rows = np.flatnonzero((d[:,3]==0)&np.isin(nominal,CFG[group]))
    for b in CFG[group]:
        r = d[rows[nominal[rows]==b]]
        r = r[np.lexsort((r[:,1],r[:,0]))]
        check(np.array_equal(r[:,1],np.tile(np.arange(0,1024,b),2)) and
              np.all(r[:,0]==np.repeat([0,1],len(r)//2)) and np.all(r[:,2]==np.minimum(b,1024-r[:,1])) and
              np.all(r[:,12]==r[:,13]) and r[:,16].sum()==19470, f'{group} B{b} coverage')
    if smoke:
        # Smallest actual query count, including the B44 boundary tail.
        rows = rows[[np.argmin(d[rows,2])]]
    return pages,d,rows,files


def generate(raw, workers, smoke=False):
    raw = Path(raw)
    raw.mkdir(parents=True,exist_ok=True)
    for name in ('slabs.json','slabs.npz'):
        if (raw/name).exists():
            raise FileExistsError(raw/name)
    sys.path.insert(0,str(E17/'code'))
    from landing import compile_clock
    from media_cache import CLOCK as source_clock, LAND as source_write
    check((source_clock,source_write)==(CLOCK,WRITE) and BIN==750000, 'unexpected HBF clock')
    run = compile_clock()
    ready = np.zeros(max(CFG['chunks_mib'])*256,'f8')
    signatures,unique,keys,refs = {},[],[],[]
    info = dict(version=VERSION,smoke=smoke,ticks_per_ms=CLOCK,bin_ticks=BIN,write_ticks=WRITE,
                group_order=list(RUNS),grid_sha256=sha(GRID),workers=workers,groups={},inputs={})
    for file in (Path(__file__).resolve(),E16/'code/media.cpp',E17/'code/landing.py',E17/'code/media_cache.py'):
        info['inputs'][str(file.relative_to(HERE.parents[1]))] = sha(file)
    for g,group in enumerate(RUNS):
        pages,d,rows,files = stream(group,smoke)
        info['inputs'].update(files)
        start = len(refs)
        for i in rows:
            n,off = int(d[i,13]),int(d[i,20])
            for mib in CFG['chunks_mib']:
                lo = len(refs)
                step = mib*256
                for a in range(off,off+n,step):
                    block = pages[a:min(a+step,off+n)]
                    digest = hashlib.sha256(block).digest()
                    idx = signatures.setdefault(digest,len(unique))
                    if idx==len(unique):
                        unique.append(block)
                    refs.append(idx)
                keys.append((g,i,mib,lo,len(refs)-lo))
        info['groups'][group] = dict(rows=len(rows),keys=len(rows)*len(CFG['chunks_mib']),
                                     references=len(refs)-start,pages_per_size=int(d[rows,13].sum()))
        print(group,info['groups'][group],flush=True)
    counts = np.asarray([len(x) for x in unique],dtype='i8')
    info.update(unique_segments=len(unique),unique_replay_pages=int(counts.sum()),references=len(refs))
    print('unique requests',len(unique),'of',len(refs),'pages to replay',counts.sum(),flush=True)

    def evaluate(block):
        ticks = np.empty(len(block),'i8')
        duration = run(len(block),block.ctypes.data,ready.ctypes.data,ticks.ctypes.data)
        check(np.isfinite(duration) and round(duration*CLOCK)==ticks[-1] and
              ticks[0]>=60_000_000+64_000+WRITE and np.all(np.diff(ticks)>=WRITE),
              'invalid physical landing trace')
        return int(ticks[-1]),profile(ticks)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ends,profiles = zip(*pool.map(evaluate,unique))
    ptr = np.cumsum([0]+list(map(len,profiles)),dtype='i8')
    check(sum(len(unique[j]) for j in refs)==sum(x['pages_per_size'] for x in info['groups'].values())*
          len(CFG['chunks_mib']), 'segmentation lost or duplicated pages')
    with (raw/'slabs.npz').open('xb') as fp:
        np.savez_compressed(fp,keys=np.asarray(keys,'i8'),refs=np.asarray(refs,'i4'),
                            pages=counts,duration=np.asarray(ends,'i8'),ptr=ptr,busy=np.concatenate(profiles),
                            sha256=np.frombuffer(b''.join(signatures),dtype='u1').reshape(-1,32))
    info.update(slabs_sha256=sha(raw/'slabs.npz'),samples=int(ptr[-1]))
    with (raw/'slabs.json').open('x') as fp:
        json.dump(info,fp,indent=2)
        fp.write('\n')
    print('done',info['samples'],'cumulative occupancy samples',flush=True)


def self_test(workers):
    with TemporaryDirectory() as tmp:
        raw = Path(tmp)
        generate(raw,workers,True)
        for group in RUNS:
            table = load(raw,group)
            _,d,rows,_ = stream(group,True)
            with np.load(E17/'results/cache-001/raw'/(RUNS[group]+'.npz')) as c:
                absolute = c['C_ticks']
            for (i,mib),parts in table.items():
                check(sum(p.n for p in parts)==d[i,13] and all(p.n==mib*256 for p in parts[:-1]),
                      'chunk extent mismatch')
                for p in parts:
                    check(p.occupied(-1)==0 and p.occupied(p.ms)==p.n*WRITE/CLOCK and
                          p.occupied(p.ms+1)==p.occupied(p.ms), 'endpoints')
                if len(parts)==1:
                    check(round(parts[0].ms*CLOCK)==absolute[i], 'whole batch differs from E017')
            print('sample PASS',group,'row',rows[0],'actual B',int(d[rows[0],2]),'keys',len(table),flush=True)
    # Exact edges including a page straddling an edge, a short last bin and
    # a last write finishing exactly on an edge. Exercise interpolation bounds.
    for end in [BIN*4,BIN*4+1,BIN*4+123456]:
        ticks = np.array([BIN-5000,BIN+1600,2*BIN+WRITE,end],dtype='i8')
        q = profile(ticks)
        p = Slab(end,len(ticks),memoryview(q/CLOCK))
        for x in np.r_[np.arange(0,end,BIN),end,np.linspace(0,end,1001)]:
            truth = np.clip(x-ticks+WRITE,0,WRITE).sum()
            err = abs(p.occupied(x/CLOCK)*CLOCK-truth)
            check(err <= (1e-6 if x==end or x%BIN==0 else BIN/4+1e-6), 'occupancy error')
    print('synthetic partial-bin checks PASS')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path,nargs='?')
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test and args.raw is None:
        self_test(args.workers)
    elif args.raw is not None and not args.self_test:
        generate(args.raw,args.workers)
    else:
        parser.error('pass a new raw folder or --self-test')
