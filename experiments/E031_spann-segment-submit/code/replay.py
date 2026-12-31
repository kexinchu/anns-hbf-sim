"""Replay measured ordered SQ prefix publications on the E030 indexed B64/W2 clock."""
import argparse
from collections import defaultdict
import ctypes as C
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
E030 = EXP/'E030_spann-fused-submit'
ANCHOR = E030/'results/confirm-indexed-001/raw'
spec = importlib.util.spec_from_file_location('indexed_clock',E030/'code/replay.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
check = old.check
HZ = 3_000_000_000
US = HZ//1000
GRAINS = (0,65536,131072,262144,524288)
SCALE = 14.56128/67
MODES = ('held','early')


def compile_clock(directory, source=HERE/'clock.cpp'):
    """Keep E027's bank/channel/receiver, include its archived meters verbatim."""
    src = (old.CLOCK/'clock.cpp').read_text()
    before, separator, _ = src.partition('using T = int64_t;')
    check(separator and 'struct Controller {' in before, 'archived controller changed')
    (directory/'controller.hpp').write_text(before)
    so = directory/'clock.so'
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',
                    '-I',str(directory),str(source),'-o',str(so)],check=True)
    lib = C.CDLL(str(so))
    lib.segmented.argtypes = [C.c_int]*4+[C.c_void_p]*13
    lib.segmented.restype = C.c_int
    lib.reset_meter.argtypes = [C.c_int]
    lib.reset_meter.restype = None
    lib.read_meter.argtypes = [C.c_void_p]
    lib.read_meter.restype = None
    return lib


def run_clock(lib, meta, work, pages, refs, spans, gate_ends, delays, grain=old.GRAIN, capacity=old.CAP,
              *, engine=None, extra_outputs=(), parallel_banks=False):
    """Absolute observed times are written for every interval [previous_end,end)."""
    seq = np.ascontiguousarray(np.concatenate(gate_ends),dtype='i4')
    offsets = np.r_[0,np.cumsum([len(x) for x in gate_ends])].astype('i4')
    times = np.ascontiguousarray(np.concatenate(delays),dtype='i8')
    check(len(seq)==len(times) and len(offsets)==len(meta)+1, 'bad gate vectors')
    for b,(ends,t) in enumerate(zip(gate_ends,delays,strict=True)):
        check(len(ends)==len(t)>0 and np.all(np.diff(np.r_[0,ends])>0) and ends[-1]==meta[b,1] and
              np.all(np.diff(t)>=0) and t[0]>=0 and t[-1]<=int(np.floor(meta[b,4]*HZ+.5)), 'noncausal gate')
    seen = np.full((len(times),3),-1,'i8')
    score_rx = np.empty(len(work),'i8')
    front_rx = np.empty(len(meta),'i8')
    log, stats = np.empty((len(work),26)), np.empty(10)
    args = (meta,work,pages,refs,spans,log,stats,offsets,seq,times,seen,score_rx,front_rx,*extra_outputs)
    check(all(a.flags.c_contiguous for a in args), 'non-contiguous input to C++')
    lib.reset_meter(int(parallel_banks))
    engine = lib.segmented if engine is None else engine
    check(engine(len(meta),grain,capacity,2,*(a.ctypes.data for a in args))==len(work), 'scheduler result')
    meter = np.empty(8,'i8')
    lib.read_meter(meter.ctypes.data)
    old.validate(grain,capacity,2,(meta,work,pages,refs,spans),log,stats)
    check(np.all(seen>=0) and np.all(np.diff(seen,axis=1)>=0) and meter[0]==stats[8]
          and meter[-1]==round(stats[9]*HZ) and np.all(front_rx>=0) and np.all(score_rx>=0),
          'issue, transfer or receive-overlap ledger mismatch')
    return log,stats,meter,seen,score_rx,front_rx


def positive(r,field):
    v = float(r[field])
    check(np.isfinite(v) and v>0, 'invalid '+field)
    return v


def lead_with_tail(prod, end, ready, whole_prod, whole_end, whole_last):
    """Keep whole's already-paid trailing work at its calibrated baseline gate."""
    check(0 < ready[0] <= ready[-1] <= end and 0 < whole_last <= whole_end,
          'release timestamp lies outside graph endpoints')
    tail = prod*(end-ready[-1])/end
    whole_tail = whole_prod*(whole_end-whole_last)/whole_end
    diff = tail-whole_tail
    within = prod*(ready[-1]-ready)/end
    return within+max(0.,diff), within, diff


def input_samples(path, counts, anchor, grains=GRAINS):
    """One uninstrumented graph cost and one timed gate vector per matched trial."""
    timing, released = {}, defaultdict(dict)
    for r in old.csv_rows(path/'timing.csv'):
        key = tuple(int(r[k]) for k in ('batch','trial','grain'))
        check(key not in timing, 'duplicate producer trial')
        timing[key] = r
    for r in old.csv_rows(path/'releases.csv'):
        key = tuple(int(r[k]) for k in ('batch','trial','grain'))
        j = int(r['ordinal'])
        check(j not in released[key], 'duplicate ordinal')
        released[key][j] = r
    cfg = json.loads((HERE.parent/'configs/paired.json').read_text())
    trials = range(cfg['gpu_repeats'])
    check(timing.keys()==released.keys()=={(b,t,g) for b in range(32) for t in trials for g in grains},
          'incomplete producer trials or grid')
    measurements = {}
    for g in grains:
        groups = []
        for b,count in enumerate(counts):
            n = int(count)
            ends = np.arange(g,n,g,dtype='i4') if g else np.empty(0,'i4')
            ends = np.r_[ends,np.int32(n)]
            lead, calibrated, delta = [], [], []
            legacy, within, tails = [], [], []
            for t in trials:
                row = timing[b,t,g]
                prod = positive(row,'production_event_us')
                samples = released[b,t,g]
                check(set(samples)==set(range(len(ends))), 'prefix list has a missing or excess interval')
                pairs = [samples[j] for j in range(len(ends))]
                check(int(row['n'])==n and int(row['rep'])==b//16 and int(row['lo'])==(b%16)*64 and
                      all(x['epoch']==row['epoch'] for x in pairs), 'batch or generation mismatch')
                np.testing.assert_array_equal([int(x['end_page']) for x in pairs],ends)
                np.testing.assert_array_equal([int(x['start_page']) for x in pairs],np.r_[0,ends[:-1]])
                us = np.array([positive(x,'ready_us') for x in pairs])
                check(np.all(np.diff(us)>=0) and np.isclose(positive(row,'first_us'),us[0],rtol=0,atol=.01),
                      'prefix timing/order disagreement')
                check(np.isclose(positive(row,'last_ready_us'),us[-1],rtol=0,atol=.01),'last prefix timing changed')
                whole = timing[b,t,0]
                whole_prod = positive(whole,'production_event_us')
                fixed, progress, tail = lead_with_tail(prod,positive(row,'graph_end_us'),us,
                    whole_prod,positive(whole,'graph_end_us'),positive(whole,'last_ready_us'))
                lead.append(us[-1]-us)
                legacy.append(prod*(us[-1]-us)/us[-1])
                calibrated.append(fixed)
                within.append(progress)
                tails.append(tail)
                delta.append(prod-whole_prod)
            groups.append(dict(ends=ends,selected=np.median(calibrated if anchor=='graph_end' else legacy,axis=0),
                               raw=np.median(lead,axis=0),delta=np.median(delta),within=np.median(within,axis=0),
                               graph_end=np.median(calibrated,axis=0),last_ready=np.median(legacy,axis=0),
                               signed_tail=np.median(tails),negative_trials=int(np.count_nonzero(np.array(tails)<0))))
        measurements[g]=groups
    return measurements


def build_gates(base, groups, mode):
    check(mode in MODES,'unknown visibility policy')
    meta = base.copy()
    ends,delays = [],[]
    for b,sample in enumerate(groups):
        terminal,production_lead = sample['ends'],sample['selected']
        meta[b,4] += SCALE*sample['delta']/1000
        prep_us = meta[b,7]*1000
        # Use the same llround(time_ms*3e9) boundary as E027 for whole batches.
        total = int(np.floor(meta[b,4]*HZ+.5))
        lead = np.floor((SCALE*production_lead + (prep_us if mode=='early' else 0))*US+.5).astype('i8')
        delay = total-lead
        check(delay[0]>=round(.010*HZ) and np.all(np.diff(lead)<=0) and lead[-1]>=(round(prep_us*US) if mode=='early' else 0),
              'gate crosses the upstream window charge or final prep')
        ends.append(terminal)
        delays.append(delay)
    return meta,ends,delays


def tables(mode, grain, rep, meta, work, result, useful, hits, pending, indexed_mem, added, delta):
    log, stats, meter, seen, scrx, frrx = result
    n = len(meta)
    row = old.metrics('span',mode,rep,meta,log,stats,meter,useful,hits,delta,
                      {'indexed_bytes':indexed_mem},added if grain else 0)
    row['grain'] = grain
    first = [r for r in pending if r['ordinal']==0]
    check(len(first)==n, 'missing actual first issue')
    for field,k in [('first_ready_us','ready_tick'),('first_issue_us','first_issue_tick')]:
        row[field] = np.mean([(r[k]-r['front_start_tick'])/US for r in first])
    row['first_backpressure_us'] = row['first_issue_us']-row['first_ready_us']
    row['first_issue_from_admit_us'] = np.mean([(r['first_issue_tick']-r['admit_tick'])/US for r in first])
    row['score_no_writes_us'] = log[:,16].sum()*1000/n
    row['score_actual_us'] = (log[:,9]-log[:,8]).sum()*1000/n
    row['score_slowdown_pct'] = 100*(row['score_actual_us']/row['score_no_writes_us']-1)
    row['score_rx_overlap_us'] = scrx.sum()/US/n
    row['front_rx_overlap_us'] = frrx.sum()/US/n
    row['peak_slot_pages'] = int(stats[:,6].max())
    check(np.isclose(row['score_actual_us']-row['score_no_writes_us'],row['contention_us']) and
          row['score_rx_overlap_us']<=row['score_actual_us'] and row['front_rx_overlap_us']<=meta[:,4].mean()*1000
          and len(work)==len(log) and len(seen)==len(pending),'stage coverage mismatch')
    return row


def capture(mode,g,rep,meta,ends,delays,samples,result):
    log, _stats, _meter, seen, _score_rx, _front_rx = result
    cursor=0
    rows=[]
    for i,b in enumerate(range(rep*16,rep*16+16)):
        slab = log[log[:,0]==meta[i,0]]
        admit = round(slab[0,2]*HZ)
        front = round(slab[0,3]*HZ)
        base = 0
        for j, end in enumerate(ends[i]):
            ready,first,last = map(int,seen[cursor])
            check(ready==front+delays[i][j], 'observed gate precedes or lags schedule')
            rows.append(dict(scenario=mode,grain=g,rep=rep,batch=b,i=int(meta[i,0]),ordinal=j,
                             start_page=base,end_page=int(end),admit_tick=admit,front_start_tick=front,
                             gpu_available_tick=front+int(np.floor(meta[i,4]*HZ+.5)),
                             ready_delay_tick=int(delays[i][j]),ready_tick=ready,first_issue_tick=first,last_issue_tick=last,
                             raw_lead_us=samples[i]['raw'][j],prod_lead_us=samples[i]['selected'][j],
                             within_graph_us=samples[i]['within'][j],graph_end_lead_us=samples[i]['graph_end'][j],
                             last_ready_lead_us=samples[i]['last_ready'][j],signed_tail_delta_us=samples[i]['signed_tail'],
                             tail_clamped_trials=samples[i]['negative_trials'],producer_delta_us=samples[i]['delta'],
                             prep_us=meta[i,7]*1000))
            cursor+=1
            base=int(end)
    return rows


def run(args):
    cfg = json.loads((HERE.parent/'configs/paired.json').read_text())
    check(cfg['grains']==list(GRAINS) and cfg['rate']==SCALE and args.extra_bytes>=0,'unexpected capacity or grid')
    args.out.mkdir(parents=True,exist_ok=True)
    files = ('passes.csv','gates.csv','timeline.npz','replay_manifest.json')
    check(not any((args.out/name).exists() for name in files),'refusing to overwrite archived outputs')
    hashes = old.archive_inputs()
    for p in (ANCHOR/'timeline.npz',ANCHOR/'replay_manifest.json',ANCHOR/'passes.csv',
              args.gpu_raw/'timing.csv',args.gpu_raw/'releases.csv',args.gpu_raw/'summary.json'):
        hashes[str(p.resolve().relative_to(old.REPO))] = old.archived_sha(p.resolve())
    gpu = json.loads((args.gpu_raw/'summary.json').read_text())
    needed = {int(g):2*int(v) for g,v in gpu['extra_production_bytes'].items()}
    check(set(needed)==set(GRAINS) and needed[0]==0 and min(needed.values())>=0 and
          max(needed.values())<=args.extra_bytes, 'W2 prefix ledger exceeds specified reservation')
    cuts, pages, refs, spans, useful, hits = old.data()
    prior = json.loads((ANCHOR/'replay_manifest.json').read_text())
    check(prior['timeline_sha256']==old.sha(ANCHOR/'timeline.npz'),'unexpected E030 clock')
    indexed_mem = sum(prior['base_memory']['span'].values())+prior['extra_bytes_w2']
    key='projected_span'
    with np.load(ANCHOR/'timeline.npz') as archive:
        anchor = {s: archive[key+s] for s in ('','_stat','_meter','_meta','_work')}
    base,work = anchor['_meta'],anchor['_work']
    np.testing.assert_array_equal(base[:,1],np.diff(cuts))
    measurements = input_samples(args.gpu_raw,np.diff(cuts),args.anchor)
    allgates,summary,timeline=[],[],{}
    with TemporaryDirectory(prefix='e031-clock-') as tmp:
        lib = compile_clock(Path(tmp))
        for mode in MODES:
            for g in GRAINS:
                meta,ends,delays = build_gates(base,measurements[g],mode)
                delta = (meta[:,4]-base[:,4])*1000
                parts=[]
                records=[]
                for rep in (0,1):
                    sl=slice(16*rep,16*rep+16)
                    slab=slice(32*rep,32*rep+32)
                    ix=slice(cuts[16*rep],cuts[16*rep+16])
                    result=run_clock(lib,meta[sl],work[slab],pages,refs[ix],spans[ix],ends[sl],delays[sl])
                    if mode=='held' and g==0:
                        for observed,target in zip(result[:3],(anchor[''][slab],anchor['_stat'][rep],anchor['_meter'][rep])):
                            np.testing.assert_array_equal(observed,target)
                    rows=capture(mode,g,rep,meta[sl],ends[sl],delays[sl],measurements[g][sl],result)
                    l,s,m,f,sr,fr=result
                    parts.append(result)
                    records.extend(rows)
                    summary.append(tables(mode,g,rep,meta[sl],work[slab],(l,s[None],m[None],f,sr,fr),
                                          useful[sl],hits[rep],rows,indexed_mem,args.extra_bytes,delta[sl]))
                combined=[np.stack(q) if i in (1,2) else np.concatenate(q) for i,q in enumerate(zip(*parts))]
                row=tables(mode,g,'both',meta,work,combined,useful,hits,records,indexed_mem,args.extra_bytes,delta)
                summary.append(row)
                tag=f'{mode}_{g}'
                timeline.update({tag+k:v for k,v in zip(('','_stat','_meter','_seen','_score_rx_ticks','_front_rx_ticks'),combined)})
                timeline[tag+'_meta']=meta
                timeline[tag+'_work']=work
                allgates.extend(records)
                print(f"{tag}: {row['qps']:.2f} QPS, first eligible/issued {row['first_ready_us']:.2f}/{row['first_issue_us']:.2f} us",flush=True)
    whole={(r['scenario'],r['rep']):r for r in summary if r['grain']==0}
    for r in summary:
        r['anchor'] = args.anchor
        r['segment_state_bytes_w2'] = needed[r['grain']]
        r['minimum_deployment_bytes'] = indexed_mem+needed[r['grain']]
        own=whole[r['scenario'],r['rep']]
        historic=whole['held',r['rep']]
        for text,ref in (('whole',own),('E030',historic)):
            r['qps_gain_vs_'+text+'_pct']=100*(r['qps']/ref['qps']-1)
            r['p99_gain_vs_'+text+'_us']=(ref['p99_ms']-r['p99_ms'])*1000
            r['wall_margin_vs_'+text+'_us_batch']=(ref['ms']-r['ms'])*1000*64/r['queries']
    old.write_rows(args.out/files[0],summary)
    old.write_rows(args.out/files[1],allgates)
    with (args.out/files[2]).open('xb') as f:
        np.savez_compressed(f,**timeline)
    meta=dict(scale=SCALE,anchor=args.anchor,whole='E030 confirm-indexed-001 projected_span',extra_segment_bytes_w2=args.extra_bytes,
              indexed_bytes=indexed_mem,hz_ticks_per_ms=HZ,stage='single GPU nonpreemptive; original score/slabs/window',
              gate='held adds old prep-sized visibility delay to each physical publication; early releases on production',
              tick_order='drain same-tick media events before exposing another prefix, retain global batch/page issue order',
              active_score='actual score includes only original free price plus measured overlap charge in simulated receiver clock',
              archived_sha256=hashes,source_sha256={str(p):old.sha(p) for p in (Path(__file__),HERE/'clock.cpp',Path(old.__file__))})
    with (args.out/files[3]).open('x') as f:
        json.dump(meta,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-raw',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--anchor',choices=['graph_end','last_ready'],default='graph_end',
                   help='use the measured graph end or the earlier final-publication anchoring sensitivity')
    p.add_argument('--extra-bytes',type=int,required=True,help='W2 production peak added by segmented descriptors/controls')
    run(p.parse_args())
