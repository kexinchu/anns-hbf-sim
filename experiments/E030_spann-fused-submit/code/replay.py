"""Replay a measured, signed 4060 page-builder delta at E022's B64/W2 publish gate."""
import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

REPO = Path(__file__).resolve().parents[3]
EXP = REPO / 'experiments'
CLOCK = EXP / 'E027_bandwidth-accounting/results/replay-001/raw'
BASE = EXP / 'E022_fused-pairs/results/parallel-001/raw'
TRACE = EXP / 'E025_shared-page/results/gpu-001/raw'
FRONT = EXP / 'E021_software-feed/results/confirm-001/raw'
ORIGINAL = EXP / 'E016_batch-flow/results/gpu-001/raw/trace.npz'
ANSWERS = REPO / 'build/tier30/spann/staged/p35.npz'
TRUTH = REPO / 'build/laion-ivf/scale/data/30m.gt.npy'
sys.path.insert(0, str(EXP / 'E021_software-feed/code'))
from test_service import call, compile_engine, validate

RATIO = 67 / 14.56128
GRAIN = 524288
CAP = 2 * GRAIN
WINDOW = 2
GIB = 1 << 30


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archived_sha(path):
    receipt = json.loads((path.parent.parent/'run.json').read_text())
    digest = sha(path)
    key = str(path.relative_to(REPO))
    check(receipt['status'] == 'completed' and receipt['raw_sha256'][key] == digest,
          f'archived file changed or run incomplete: {path}')
    return digest


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open('x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def read_delta(path, paths):
    costs = {}
    for row in csv_rows(path):
        bat, mode, us = int(row['batch']), row['path'], float(row['delta_us'])
        check(mode in ('full','span') and 0 <= bat < 32 and np.isfinite(us), 'invalid delta row')
        check((mode,bat) not in costs, f'duplicate {mode} batch {bat}')
        costs[mode,bat] = us
    return {mode: np.array([costs[mode,i] for i in range(32)]) for mode in paths}


def archive_inputs():
    archived = [CLOCK/'timeline.npz', CLOCK/'clock.cpp', BASE/'timeline.npz', BASE/'grid.csv',
                FRONT/'kernels.csv', FRONT/'calibration.csv', ORIGINAL,
                *(TRACE/n for n in ('old.pages.i32', 'masks.u8', 'refs.u16', 'trace.npz'))]
    hashes = {str(p.relative_to(REPO)):archived_sha(p) for p in archived}
    owners = json.loads((EXP/'E020_return-path/results/owners-001/raw/summary.json').read_text())['inputs']
    for p in (ANSWERS, TRUTH):
        key = str(p.relative_to(REPO))
        hashes[key] = sha(p)
        check(owners[key] == hashes[key], f'query answers or truth changed: {key}')
    return hashes


def data():
    with np.load(TRACE/'trace.npz') as z:
        check(z['modes'][0]=='base', 'unexpected mask ordering')
        cuts = z['cuts']
        answers = z['keys'][:,0,2].reshape(2048,10).astype('i4')
    with np.load(ANSWERS) as z:
        np.testing.assert_array_equal(answers, z['answers'])
    truth = np.load(TRUTH)[256:1280]
    hits = (answers.reshape(2,1024,10,1)==truth[None,:,None,:]).any(3).sum((1,2))
    check(list(hits)==[9735,9735], 'frozen top-10 recall changed')
    pages = np.memmap(TRACE/'old.pages.i32', '<i4', 'r')
    check(cuts.shape==(33,) and cuts[0]==0 and cuts[-1]==len(pages)==31143678, 'SPANN trace size changed')
    masks = np.memmap(TRACE/'masks.u8','u1','r',shape=pages.shape)
    refs = np.memmap(TRACE/'refs.u16','<u2','r',shape=pages.shape).astype('i4')
    check(masks.min()>=1 and masks.max()<=15 and int(refs.sum())==80870579, 'bad demand masks or count')
    useful = np.add.reduceat(np.bitwise_count(masks), cuts[:-1], dtype=np.int64) * 1024
    widths = np.array([0]+[m.bit_length()-(m&-m).bit_length()+1 for m in range(1,16)],'u1')[masks]
    check(int(useful.sum())==68008274*1024 and int(widths.sum())==69260084, 'demand byte accounting changed')
    return cuts, pages, refs, widths, useful, hits


def credit_limit(mode, ids):
    # Only kernels in the replaced page-builder region qualify. Exclude the
    # common publish and unclassified memset, host, route, prep and scoring costs.
    names = {'mark_pages','count_words','scan_blocks','emit_pages','submit_range'}
    if mode == 'span':
        names.add('mask_rows')
    cal = {int(r['j']):r for r in csv_rows(FRONT/'calibration.csv') if r['mode']==mode}
    clocks = [[] for _ in range(32)]
    for r in csv_rows(FRONT/'kernels.csv'):
        if r['mode']==mode and r['name'] in names:
            clocks[int(r['j'])].append((r['name'],float(r['scaled_ms'])))
    limit = []
    for j, group in enumerate(clocks):
        check(sorted(n for n,t in group)==sorted(names) and int(cal[j]['i'])==ids[j],
              'attribution of historical builder kernels changed')
        factor = min(1, float(cal[j]['wall_ms'])/float(cal[j]['dev_ms']))
        limit.append(sum(t for n,t in group)*factor*1000)
    return np.array(limit)


def deployment(meta, path):
    with np.load(ORIGINAL) as z:
        records = z['data']
        base = int(records[:,18].max() - z['fixed_buffers'].sum())
        ids = meta[:,0].astype(int)
        np.testing.assert_array_equal(meta[:,1], records[ids,13])
    peak = int(meta[:,1].max())
    inputs = dict(base_bytes=base, added_window_state_bytes=30_000_000+28*peak+(4<<20),
                  software_scratch_bytes=40<<20, expanded_window_scratch_bytes=2*(30_000_000+28*(CAP-peak)),
                  row_masks_bytes=2*30_000_000 if path=='span' else 0, receive_pool_bytes=4096<<20)
    expected, = [r for r in csv_rows(BASE/'grid.csv') if r['key']=='confirm-001_parallel_cold_'+path]
    check(sum(inputs.values())==round(float(expected['vram_gib'])*GIB), 'E022 memory ledger mismatch')
    return inputs


def simulate(engine, lib, meta, work, pages, refs, widths, cuts, rep):
    lo = rep*16
    sl = slice(cuts[lo], cuts[lo+16])
    args = (meta[lo:lo+16], work[lo*2:lo*2+32], pages, refs[sl], widths[sl])
    meter = np.empty(8, 'i8')
    lib.reset_meter(0)
    log, stats = call(engine, GRAIN, CAP, WINDOW, args)
    validate(GRAIN,CAP,WINDOW,args,log,stats)
    lib.read_meter(meter.ctypes.data)
    check(meter[0]==stats[8] and meter[-1]==round(stats[9]*3e9), 'received count or bytes mismatched')
    check(abs(stats[5]*3e9-sum(int(v) for v in meter[[2,1,4,5,6,7]]))<4*len(args[3]),
          'controller residence counter mismatch')
    return log, stats, meter


def prices(raw_us, factor, limits):
    return np.maximum(raw_us*factor,-limits)


def metrics(path, scenario, rep, meta, log, stats, meter, useful, hits, cost, ledger, extra):
    ms, active = stats[:,:2].sum(0)
    lat = []
    for i in meta[:,0]:
        slab = log[log[:,0]==i]
        check(len(slab)==2 and list(slab[:,1])==[0,1], 'missing segment')
        lat.append(slab[1,10]-slab[0,2])
    n = len(lat)*64
    used = int(useful.sum())
    peak = sum(ledger.values())+extra
    return dict(path=path,scenario=scenario,rep=rep,queries=n,ms=ms,qps=n*1000/ms,
                mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),
                inflight_pct=100*active/ms,active_ms=active,
                useful_gbs=used/ms/1e6,useful_active_gbs=used/active/1e6,
                wire_gbs=int(meter[:,7].sum())/ms/1e6,wire_bytes=int(meter[:,7].sum()),useful_bytes=used,
                pages=int(meter[:,0].sum()),scored=int(log[:,15].sum()),max_qd=int(stats[:,7].max()),
                front_us=meta[:,4].mean()*1000,charged_delta_us=cost.mean(),
                wait_us=log[:,11].sum()*1000/len(meta),contention_us=log[:,12].sum()*1000/len(meta),
                recall=float(np.sum(hits))/(10*n),memory_bytes=peak,base_bytes=sum(ledger.values()),
                extra_bytes=extra,memory_budget_ok=int(peak<=7*GIB))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--delta', type=Path, required=True, help='CSV batch 0..31, path full/span, delta_us=new-old (4060)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--paths', nargs='+', choices=['span','full'], default=['span'])
    ap.add_argument('--extra-bytes', type=int, default=0, help='whole W2 peak incremental allocation, including both slots')
    ap.add_argument('--unscaled', action='store_true', help='include 1:1 4060 delta, subject to the same credit limit')
    ap.add_argument('--baseline-cache', type=Path, help='completed E030 RAW directory with matching baseline timeline')
    a = ap.parse_args()
    check(a.extra_bytes>=0 and len(a.paths)==len(set(a.paths)), 'invalid memory cost or duplicate path')
    names = ('passes.csv','bills.csv','timeline.npz','replay_manifest.json')
    a.out.mkdir(exist_ok=True, parents=True)
    check(not any((a.out/n).exists() for n in names), 'refusing to overwrite replay output')
    costs = read_delta(a.delta,a.paths)
    digests = archive_inputs()
    cuts, pages, refs, span, useful, hits = data()
    factors = dict(baseline=0.,projected=1/RATIO,half_projected=.5/RATIO)
    if a.unscaled:
        factors['unscaled'] = 1.
    with np.load(CLOCK/'timeline.npz') as z, np.load(BASE/'timeline.npz') as b:
        source, original = dict(z), dict(b)
    cache = {}
    if a.baseline_cache:
        prior = a.baseline_cache.resolve()
        run_raw = next((d for d in (prior,*prior.parents) if d.name=='raw' and (d.parent/'run.json').is_file()), None)
        check(run_raw is not None, 'baseline cache must belong to an archived E030 run')
        receipt = json.loads((run_raw.parent/'run.json').read_text())
        cache_digest = sha(prior/'timeline.npz')
        files = {str((prior/f).relative_to(REPO)) for f in ('timeline.npz','replay_manifest.json')}
        check(receipt['status']=='completed' and receipt['experiment_id']=='E030' and files<=set(receipt['raw_paths']),
              'incomplete or unregistered baseline cache')
        cache_manifest = json.loads((prior/'replay_manifest.json').read_text())
        check(cache_manifest['timeline_sha256']==cache_digest, 'cached timeline changed')
        check(cache_manifest['archived_inputs_sha256']==digests and cache_manifest['script_sha256']==sha(Path(__file__)),
              'incompatible baseline cache')
        with np.load(prior/'timeline.npz') as z:
            cache = dict(z)
    bill, summary, outputs, mem = [], [], {}, {}
    with TemporaryDirectory(prefix='e030-clock-') as tmp:
        so = Path(tmp)/'clock.so'
        engine = compile_engine(CLOCK/'clock.cpp', so)
        lib = ctypes.CDLL(str(so))
        lib.reset_meter.argtypes = [ctypes.c_int]
        lib.reset_meter.restype = None
        lib.read_meter.argtypes = [ctypes.c_void_p]
        lib.read_meter.restype = None
        for path in a.paths:
            key = 'parallel_'+path
            ref = 'confirm-001_parallel_cold_'+path
            base, work = source[key+'_meta'], source[key+'_work']
            np.testing.assert_array_equal(np.delete(base,3,axis=1),np.delete(original[ref+'_meta'],3,axis=1))
            np.testing.assert_array_equal(base[:,3],cuts[:-1])
            np.testing.assert_array_equal(base[:,1],np.diff(cuts))
            for suffix in ('','_stat','_work'):
                np.testing.assert_array_equal(source[key+suffix],original[ref+suffix])
            limits = credit_limit(path,base[:,0])
            mem[path] = deployment(base,path)
            lanes = span if path=='span' else np.full_like(span,4)
            same = {}
            for scenario, factor in factors.items():
                m = base.copy()
                charge = prices(costs[path],factor,limits)
                m[:,4] += charge/1000.
                check(np.all(m[:,4] >= m[:,7]+.010), 'credit exceeded route/front allocation')
                tag = scenario+'_'+path
                for j, usd in enumerate(charge):
                    bill.append(dict(path=path,scenario=scenario,batch=j,i=int(m[j,0]),delta_us=costs[path][j],
                                     factor=factor,uncapped_delta_us=costs[path][j]*factor,credit_limit_us=limits[j],
                                     charged_us=usd,old_gate_us=base[j,4]*1000,gate_us=m[j,4]*1000))
                logs, stats, meters = [], [], []
                for rep in (0,1):
                    sl = slice(rep*16, (rep+1)*16)
                    group = slice(rep*32,(rep+1)*32)
                    identity = (rep,m[sl,4].tobytes())
                    if scenario=='baseline' and tag in cache:
                        value = (cache[tag][group],cache[tag+'_stat'][rep],cache[tag+'_meter'][rep])
                    elif identity in same:
                        value = same[identity]
                    else:
                        value = simulate(engine,lib,m,work,pages,refs,lanes,cuts,rep)
                    if scenario=='baseline':
                        for result,expected in zip(value,(source[key][group],source[key+'_stat'][rep],source[key+'_meter'][rep])):
                            np.testing.assert_array_equal(result,expected)
                    same[identity] = value
                    log, st, mt = value
                    logs.append(log); stats.append(st); meters.append(mt)
                    inc = 0 if scenario=='baseline' else a.extra_bytes
                    summary.append(metrics(path,scenario,rep,m[sl],log,st[None],mt[None],useful[sl],hits[rep],
                                           charge[sl],mem[path],inc))
                log, sts, mts = np.concatenate(logs), np.array(stats), np.array(meters)
                outputs.update({tag:log,tag+'_stat':sts,tag+'_meter':mts,tag+'_meta':m,tag+'_work':work})
                row = metrics(path,scenario,'both',m,log,sts,mts,useful,hits,charge,mem[path],inc)
                summary.append(row)
                print(f"{path} {scenario}: {row['qps']:.3f} QPS, {row['useful_gbs']:.3f} useful GB/s",flush=True)
    write_rows(a.out/names[0],summary)
    write_rows(a.out/names[1],bill)
    with (a.out/names[2]).open('xb') as f:
        np.savez_compressed(f,**outputs)
    manifest = dict(paths=a.paths,rate=factors,credit='replaced E021 projected kernel fees after clipping; excludes memset and publish',
                    extra_bytes_w2=a.extra_bytes,base_memory=mem,batch=64,window=2,qd=20000,ticks_per_ms=3000000000,
                    grain=GRAIN,cap_pages=CAP,delta_csv=str(a.delta),delta_sha256=sha(a.delta),
                    script_sha256=sha(Path(__file__)),wrapper_sha256=sha(EXP/'E021_software-feed/code/test_service.py'),
                    timeline_sha256=sha(a.out/names[2]),archived_inputs_sha256=digests,baseline_cache=str(a.baseline_cache) if a.baseline_cache else None,
                    baseline_cache_timeline_sha256=cache_digest if a.baseline_cache else None)
    with (a.out/names[3]).open('x') as f:
        json.dump(manifest,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()
