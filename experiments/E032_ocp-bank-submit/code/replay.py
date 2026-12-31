"""Replay real GPU logical addresses and measured prefix gates with a Base Die bank FIFO ablation."""
import argparse
import ctypes as C
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
E031 = HERE.parents[1] / 'E031_spann-segment-submit'
spec = importlib.util.spec_from_file_location('segment_replay', E031/'code/replay.py')
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)
old = sr.old
GRAINS = (0, 262144)
MODES = ('parallel', 'fifo')


def compile_clock(directory):
    lib = sr.compile_clock(directory, HERE/'bank_clock.cpp')
    lib.ocp_segmented.argtypes = [C.c_int]*4 + [C.c_void_p]*14
    lib.ocp_segmented.restype = C.c_int
    return lib


def run_clock(lib, meta, work, commands, refs, widths, ends, delays, mode, **kwargs):
    sr.check(mode in MODES, 'invalid bank policy')
    sr.check(commands.ndim == 2 and commands.shape[1] == 2 and commands.dtype == '<u4', 'invalid SQ layout')
    sr.check(np.all(meta[:,3] >= 0) and np.all(meta[:,3]+meta[:,1] <= len(commands)), 'batch outside SQ')
    bank_stats = np.empty((len(meta),4), dtype='i8')
    result = sr.run_clock(lib, meta, work, commands, refs, widths, ends, delays, engine=lib.ocp_segmented,
                          extra_outputs=(bank_stats,), parallel_banks=mode == 'parallel', **kwargs)
    meter = result[2]
    np.testing.assert_array_equal(bank_stats[:,1:3].sum(axis=0), meter[2:4])
    sr.check(np.all(bank_stats[:,3] >= bank_stats[:,0] + 20*sr.US), 'impossible sense/return order')
    if mode == 'parallel':
        sr.check(meter[2] == 0 and meter[3] == 0, 'flat banks incorrectly charge wait')
    integrated = result[1][5]*sr.HZ
    accounted = sum(int(meter[i]) for i in (1,2,4,5,6,7))
    sr.check(abs(integrated-accounted) < 4*len(refs), 'unaccounted request residence time')
    return result, bank_stats


def read_commands(path, pages, widths, cuts):
    sr.check(path.stat().st_size == len(pages)*8, 'expected x,z for every admitted source page')
    commands = np.memmap(path, '<u4', 'r', shape=(len(pages),2))
    masks = np.memmap(old.TRACE/'masks.u8','u1','r', shape=(len(pages),))
    first_lane = np.array([0]+[(m & -m).bit_length()-1 for m in range(1,16)], dtype='u4')
    for start,end in zip(cuts[:-1], cuts[1:], strict=True):
        select = slice(start,end)
        page = pages[select]
        x,z = commands[select].T
        # Independent host-side check of every actual descriptor, including range start.
        np.testing.assert_array_equal(x, (page//16)*64 + first_lane[masks[select]]*16)
        np.testing.assert_array_equal(z, (widths[select].astype('u4')*16) + page%16)
    return commands


def whole_builder(path):
    timing = old.csv_rows(path/'timing.csv')
    rows = {(int(r['batch']),int(r['trial'])):sr.positive(r,'production_event_us')
            for r in timing if int(r['grain']) == 0}
    sr.check(set(rows) == {(b,t) for b in range(32) for t in range(7)}, 'missing whole-queue calibration')
    return np.array([np.median([rows[b,t] for t in range(7)]) for b in range(32)])


def batch_table(mode, g, rep, meta, log, gate_rows, banks):
    first_gates = [r for r in gate_rows if r['ordinal'] == 0]
    rows = []
    for k, (gate, bank) in enumerate(zip(first_gates,banks,strict=True)):
        sense,wait,queued,ack = map(int, bank)
        admit,front,ready,accepted = (gate[n] for n in ('admit_tick','front_start_tick','ready_tick','first_issue_tick'))
        slab = log[log[:,0] == meta[k,0]]
        end = round(slab[-1,10]*sr.HZ)
        n = int(meta[k,1])
        sr.check(admit <= front <= ready <= accepted <= sense <= ack <= end, 'batch events out of order')
        rows.append(dict(bank_mode=mode,grain=g,rep=rep,batch=gate['batch'],pages=n,
                         admit_tick=admit,front_start_tick=front,ready_tick=ready,accept_tick=accepted,
                         first_sense_tick=sense,first_ack_tick=ack,end_tick=end,
                         first_ready_us=(ready-front)/sr.US,first_accept_us=(accepted-front)/sr.US,
                         first_sense_us=(sense-front)/sr.US,first_ack_us=(ack-front)/sr.US,
                         first_sense_from_admit_us=(sense-admit)/sr.US,
                         bank_wait_ticks=wait,bank_wait_pages=queued,mean_bank_wait_us=wait/(n*sr.US),
                         latency_ms=(end-admit)/sr.HZ))
    return rows


def add_metrics(row, batches):
    row['bank_mode'] = row['scenario']
    for field in ('first_accept_us','first_sense_us','first_ack_us','first_sense_from_admit_us'):
        row[field] = float(np.mean([b[field] for b in batches]))
    row['bank_wait_pages'] = sum(b['bank_wait_pages'] for b in batches)
    row['bank_wait_pct'] = 100*row['bank_wait_pages']/row['pages']
    row['mean_bank_wait_us'] = sum(b['bank_wait_ticks'] for b in batches)/(row['pages']*sr.US)
    row['wall_us_per_batch'] = row['ms']*1000/len(batches)
    return row


def contrasts(summary):
    lookup = {(r['bank_mode'],r['grain'],r['rep']):r for r in summary}
    output = []
    fields = ('first_ready_us','first_accept_us','first_sense_us','first_ack_us','wall_us_per_batch','p99_ms','qps')
    for rep in (0,1,'both'):
        for field in fields:
            # All contrasts positive for a benefit. Report p99 on the microsecond scale.
            factor = 1000 if field == 'p99_ms' else (-1 if field == 'qps' else 1)
            units = 'QPS' if field == 'qps' else 'us'
            gains = {mode:factor*(lookup[mode,0,rep][field]-lookup[mode,262144,rep][field]) for mode in MODES}
            output.append(dict(rep=rep,metric=field,units=units,parallel_gain=gains['parallel'],
                               fifo_gain=gains['fifo'],gain_removed_by_fifo=gains['parallel']-gains['fifo']))
    return output


def run(args):
    cfg = json.loads((HERE.parent/'configs/paired.json').read_text())
    sr.check(list(GRAINS)==cfg['grains'] and cfg['gpu_repeats']==7, 'unexpected experiment grid')
    fixed = dict(channels=16, dies_per_channel=4, banks_per_die=16, pages_per_bank_block=256,
                 qd=20000, sense_us=20, page_bytes=4096, channel_GBps=192, window=2,
                 batch=64, score_slab_pages=old.GRAIN, passes=2, queries_per_pass=1024, rate=sr.SCALE)
    sr.check(all(cfg[k] == v for k,v in fixed.items()), 'configuration disagrees with the calibrated clock')
    args.out.mkdir(exist_ok=True, parents=True)
    files = ('passes.csv','batches.csv','gates.csv','contrasts.csv','timeline.npz','manifest.json')
    sr.check(not any((args.out/f).exists() for f in files), 'output already exists')
    anchor_timing = E031/'results/confirm-001/raw'
    timing_run = json.loads((args.gpu_raw.parent/'run.json').read_text())
    wire_run = json.loads((args.commands.parent.parent/'run.json').read_text())
    input_mode = 'frozen_E031_cuda' if args.frozen_e031_timing else 'fresh_E032_cuda'
    if not args.frozen_e031_timing and timing_run['environment'].get('reservation_mode') == 'gpu-shared-timing':
        input_mode = 'fresh_E032_cuda_co_resident'
    timing_experiment = 'E031' if args.frozen_e031_timing else 'E032'
    sr.check(timing_run['experiment_id']==timing_experiment and 'gpu' in timing_run['environment'],
             'producer timing archive does not match the requested measurement mode')
    sr.check(wire_run['experiment_id']=='E032' and args.commands.name=='commands.bin', 'unexpected SQ archive')
    wire_source = 'gpu' if 'gpu' in wire_run['environment'] else 'host_fixture'
    sr.check(wire_source=='gpu' or args.frozen_e031_timing, 'the primary paired comparison requires GPU SQs')
    paths = [args.commands,args.gpu_raw/'timing.csv',args.gpu_raw/'releases.csv',args.gpu_raw/'summary.json',
             anchor_timing/'timing.csv', sr.ANCHOR/'timeline.npz',sr.ANCHOR/'replay_manifest.json']
    hashes = old.archive_inputs()
    for p in paths:
        hashes[str(p.resolve().relative_to(old.REPO))] = old.archived_sha(p.resolve())
    cuts,pages,refs,widths,useful,hits = old.data()
    commands = read_commands(args.commands,pages,widths,cuts)
    with np.load(sr.ANCHOR/'timeline.npz') as z:
        original,work = z['projected_span_meta'],z['projected_span_work']
    np.testing.assert_array_equal(original[:,1], np.diff(cuts))
    np.testing.assert_array_equal(original[:,3], cuts[:-1])
    # Replace the archived whole builder by the new measured whole before applying
    # paired within-run segmented-minus-whole deltas at the same E031 scale.
    common_delta_us = (np.zeros(len(original)) if args.frozen_e031_timing else
                       sr.SCALE*(whole_builder(args.gpu_raw)-whole_builder(anchor_timing)))
    base = original.copy()
    base[:,4] += common_delta_us/1000
    samples = sr.input_samples(args.gpu_raw, np.diff(cuts), 'graph_end',
                               sr.GRAINS if args.frozen_e031_timing else GRAINS)
    ledger = json.loads((sr.ANCHOR/'replay_manifest.json').read_text())
    index_bytes = sum(ledger['base_memory']['span'].values()) + ledger['extra_bytes_w2']
    gpu_metadata = json.loads((args.gpu_raw/'summary.json').read_text())
    extra = {int(g):int(n)*2 for g,n in gpu_metadata['extra_production_bytes'].items()}
    summary,batches,gates,timeline = [],[],[],{}
    with TemporaryDirectory(prefix='e032-clock-') as tmp:
        lib = compile_clock(Path(tmp))
        for mode in MODES:
            for g in GRAINS:
                meta,ends,delays = sr.build_gates(base,samples[g],'early')
                parts,banks,arm_gates,arm_batches = [],[],[],[]
                delta = (meta[:,4]-original[:,4])*1000
                for rep in (0,1):
                    start = rep*16
                    sl,sc = slice(start,start+16),slice(start*2,(start+16)*2)
                    ix = slice(cuts[start],cuts[start+16])
                    result,measured = run_clock(lib,meta[sl],work[sc],commands,refs[ix],widths[ix],
                                                ends[sl],delays[sl],mode)
                    rows = sr.capture(mode,g,rep,meta[sl],ends[sl],delays[sl],samples[g][sl],result)
                    for r in rows:
                        r['bank_mode'] = mode
                    measurements = batch_table(mode,g,rep,meta[sl],result[0],rows,measured)
                    parts.append(result)
                    banks.append(measured)
                    arm_gates.extend(rows)
                    arm_batches.extend(measurements)
                    local = tuple(v[None] if j in (1,2) else v for j,v in enumerate(result))
                    row = sr.tables(mode,g,rep,meta[sl],work[sc],local,useful[sl],hits[rep],rows,
                                    index_bytes,extra[g],delta[sl])
                    summary.append(add_metrics(row,measurements))
                joined = tuple((np.stack if j in (1,2) else np.concatenate)(v) for j,v in enumerate(zip(*parts)))
                row = sr.tables(mode,g,'both',meta,work,joined,useful,hits,arm_gates,index_bytes,extra[g],delta)
                summary.append(add_metrics(row,arm_batches))
                print(f"{mode} grain={g} pages={row['pages']} QPS={row['qps']:.3f} P99={row['p99_ms']:.6f} ms",flush=True)
                tag = f'{mode}_{g}'
                names = ('','_stat','_meter','_seen','_score_rx_ticks','_front_rx_ticks','_banks','_meta','_work')
                for name,value in zip(names,(*joined,np.concatenate(banks),meta,work),strict=True):
                    timeline[tag+name] = value
                gates.extend(arm_gates)
                batches.extend(arm_batches)
    for name,rows in zip(files[:4],(summary,batches,gates,contrasts(summary)),strict=True):
        for row in rows:
            row.update(timing_source=input_mode, command_source=wire_source)
        old.write_rows(args.out/name,rows)
    with (args.out/'timeline.npz').open('xb') as f:
        np.savez_compressed(f,**timeline)
    calibration = ('E031 archived whole anchor and archived prefix timing held fixed; OCP encoding costs unmeasured'
                   if args.frozen_e031_timing else
                   'E030 indexed anchor + new whole vs E031 confirm whole + paired segment vs new whole, scaled')
    metadata = dict(input_sha256=hashes,common_whole_adjustment_us=common_delta_us.tolist(),
                    calibration=calibration, timing_source=input_mode, timing_run=timing_run['run_id'],
                    command_source=wire_source, command_run=wire_run['run_id'],
                    ticks_per_ms=sr.HZ,sense_us=20,qd=20000,channels=16,dies_per_channel=4,banks_per_die=16,
                    pages_per_bank_block=256,channel_gbs=192,receiver_gbs=3000,window=2,score_slab=old.GRAIN,
                    bank_stats_fields=['min_sense_tick','sum_wait_ticks','pages_waited','first_ack_tick'])
    with (args.out/'manifest.json').open('x') as f:
        json.dump(metadata,f,indent=2)
        f.write('\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu-raw',type=Path,required=True)
    p.add_argument('--commands',type=Path,required=True)
    p.add_argument('--frozen-e031-timing',action='store_true',
                   help='secondary sensitivity: hold the old E031 GPU prefix costs and whole anchor fixed')
    run(p.parse_args())
