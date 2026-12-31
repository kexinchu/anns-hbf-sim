"""Replay bounded physical page reuse on the E032 FIFO clock and measured release schedules."""
import argparse
import csv
import ctypes as C
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
E032 = EXP.parent / 'E032_ocp-bank-submit'
spec = importlib.util.spec_from_file_location('bank32', E032/'code/replay.py')
bank32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank32)
sr = bank32.sr
TAG = 'fifo_262144'
BATCHES = 16
COLUMNS = ['physical_reads','inflight_hits','resident_hits','wire_bytes','saved_bytes',
           'pinned_sources','extra_slot_ticks','max_extra_ticks','peak_pins','physical_slot_ticks']
POLICIES = {'off':0,'issue':1,'publish':2}
EXTRA = ['doorbell_pages_examined','tentative_bindings','committed_doorbell_hits','revoked_before_commit',
         'peak_physical_pages','peak_tentative','evicted_roots','evicted_extra_slot_ticks',
         'early_inflight','early_resident']
BASE_FIELDS = dict(log='',stats='_stat',meter='_meter',seen='_seen',score_rx='_score_rx_ticks',
                   front_rx='_front_rx_ticks',bank='_banks',meta='_meta',work='_work')
SOURCES = json.loads((EXP/'configs/inputs.json').read_text())['input_sha256']


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned_input(path):
    expected = SOURCES[str(path.relative_to(ROOT))]
    check(sr.old.archived_sha(path) == expected, f'changed frozen input {path}')
    return path


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def kernel(directory):
    lib = sr.compile_clock(directory, EXP/'code/reuse_clock.cpp')
    lib.reuse_segmented.argtypes = [C.c_int]*5 + [C.c_void_p]*16 + [C.c_int]
    lib.reuse_segmented.restype = C.c_int
    lib.reuse_extra.argtypes = [C.c_void_p]
    lib.reuse_extra.restype = None
    lib.reuse_read_evictions.argtypes = [C.c_void_p]
    lib.reuse_read_evictions.restype = None
    return lib


def baseline(collection):
    raw = E032/'results'/f'replay-{collection}-001'/'raw'
    with np.load(pinned_input(raw/'timeline.npz')) as z:
        frozen = {k:z[TAG+v] for k,v in BASE_FIELDS.items()}
    gates = [r for r in csv_rows(pinned_input(raw/'gates.csv'))
             if r['bank_mode']=='fifo' and int(r['grain'])==262144]
    offsets=[0]
    ends, delays=[], []
    for b,m in enumerate(frozen['meta']):
        rows=[r for r in gates if int(r['batch'])==b]
        check([int(r['ordinal']) for r in rows]==list(range(len(rows))), 'gate order')
        cuts=[int(r['end_page']) for r in rows]
        check(cuts==[*range(262144,int(m[1]),262144),int(m[1])], 'grain mismatch')
        ends.extend(cuts)
        delays.extend(int(r['ready_delay_tick']) for r in rows)
        offsets.append(len(ends))
    frozen.update(offsets=np.array(offsets,'i4'),ends=np.array(ends,'i4'),delays=np.array(delays,'i8'))
    return frozen


def pair_opportunities(cuts, pages, commands):
    bounds=[]
    for b in range(len(cuts)-1):
        same=covered=0
        if b%BATCHES:
            start,mid,end=cuts[b-1:b+2]
            _,ix,jx=np.intersect1d(pages[start:mid],pages[mid:end],assume_unique=True,return_indices=True)
            old,new=commands[start+ix],commands[mid+jx]
            lo,need=(old[:,0]%64)//16,(new[:,0]%64)//16
            same=len(ix)
            covered=int(np.count_nonzero((lo<=need)&(lo+(old[:,1]>>4)>=need+(new[:,1]>>4))))
        bounds.append(dict(batch=b,logical=int(cuts[b+1]-cuts[b]),same_page=same,covered=covered,
                           fixed_pair=int(b%2==1)))
    assert sum(r['covered'] for r in bounds if r['fixed_pair'])==1_200_132
    return bounds


def run_pass(lib, frozen, rep, arm, commands, refs, widths, caps, cuts):
    b=BATCHES*rep
    batch=slice(b,b+BATCHES)
    slab=slice(2*b,2*(b+BATCHES))
    pages=slice(cuts[b],cuts[b+BATCHES])
    o=frozen['offsets'][b:b+BATCHES+1]
    first,last=int(o[0]),int(o[-1])
    meta,work=frozen['meta'][batch],frozen['work'][slab]
    v=dict(log=np.zeros((len(work),26)), stats=np.zeros(10), meter=np.zeros(8,'i8'),
           seen=np.full((last-first,3),-1,'i8'), score_rx=np.zeros(len(work),'i8'),
           front_rx=np.zeros(len(meta),'i8'),bank=np.zeros((len(meta),4),'i8'),
           usage=np.zeros((len(meta),len(COLUMNS)),'i8'))
    limit=sum(r['same_page'] for r in caps[batch]) if arm!='off' else 0
    hits=np.empty((limit,8),'i8')
    args=[meta,work,commands,refs[pages],widths[pages],v['log'],v['stats'],o-first,frozen['ends'][first:last],
          frozen['delays'][first:last],v['seen'],v['score_rx'],v['front_rx'],v['bank'],v['usage'],hits]
    assert all(ar.flags.c_contiguous for ar in args)
    lib.reset_meter(0)
    count=lib.reuse_segmented(BATCHES,sr.old.GRAIN,sr.old.CAP,2,POLICIES[arm],
                              *(a.ctypes.data for a in args),limit)
    check(count==len(work),'unexpected number of score groups')
    lib.read_meter(v['meter'].ctypes.data)
    usage=v['usage'].sum(axis=0)
    actual=int(usage[1]+usage[2])
    check(0<=actual<=limit and int(usage[0])+actual==pages.stop-pages.start,'logical reads')
    check(usage[0]==v['meter'][0] and usage[3]==v['meter'][7],'physical accounting')
    check(int(usage[3])+int(usage[4])==int(widths[pages].sum())*1024,'covered wire bytes')
    check(v['stats'][6]<=sr.old.CAP and v['stats'][7]<=20000,'receiver or QD overflow')
    check(int(v['log'][:,15].sum())==int(refs[pages].sum()),'candidate work mismatch')
    v['extra']=np.empty(len(EXTRA),'i8')
    lib.reuse_extra(v['extra'].ctypes.data)
    revoked=np.empty((v['extra'][3],7),'i8')
    lib.reuse_read_evictions(revoked.ctypes.data)
    check(v['extra'][4]<=sr.old.CAP,'physical slot limit exceeded')
    return v,hits[:actual].copy(),revoked


def simulate(lib,frozen,arm,commands,refs,widths,opps,cuts):
    passes,events,revoked=[],[],[]
    for rep in range(2):
        v,hits,evicted=run_pass(lib,frozen,rep,arm,commands,refs,widths,opps,cuts)
        passes.append(v)
        events.append(hits)
        revoked.append(evicted)
    joined={k:(np.stack if k in ('stats','meter','extra') else np.concatenate)([v[k] for v in passes])
            for k in passes[0]}
    if arm=='off':
        for k in joined.keys()-{'usage','extra'}:
            np.testing.assert_array_equal(joined[k],frozen[k],err_msg=f'off regression {k}')
    joined.update({k:frozen[k] for k in ('meta','work','ends','offsets','delays')})
    hits=np.concatenate(events)
    check((np.diff(hits[:,0])>0).all(),'hit list must be in logical issue order')
    return joined,hits,np.concatenate(revoked)


def reports(collection,arm,v,hits,cuts,commands,opps):
    batch_rows=[]
    for b,m in enumerate(v['meta']):
        groups=v['log'][v['log'][:,0]==m[0]]
        check(list(groups[:,1])==[0,1],'score group order')
        stats=dict(zip(COLUMNS,map(int,v['usage'][b]),strict=True))
        lo,hi=np.searchsorted(hits[:,0],[cuts[b],cuts[b+1]])
        h=hits[lo:hi]
        new,old=commands[h[:,0]],commands[h[:,1]]
        start,need=(old[:,0]%64)//16,(new[:,0]%64)//16
        direct=(start<=need)&(start+(old[:,1]>>4)>=need+(new[:,1]>>4))
        gates=slice(*map(int,v['offsets'][b:b+2]))
        beginnings=np.r_[0,v['ends'][gates][:-1]]
        tickets=[int(t) for k,t in zip(beginnings,v['seen'][gates,1],strict=True)
                 if int(k)%sr.old.GRAIN==0]
        check(len(tickets)==len(groups),'missing logical slab reservation')
        reserved=sum((round(r[10]*sr.HZ)-t)*sr.old.GRAIN for r,t in zip(groups,tickets,strict=True))
        batch_rows.append(dict(collection=collection,arm=arm,rep=b//16,**opps[b],**stats,
                               reserved_slot_ms=reserved/sr.HZ,
                               direct_hits=int(direct.sum()),hits=len(h),
                               latency_ms=groups[-1,10]-groups[0,2]))
    summary=[]
    for rep in [0,1,'both']:
        selected=[r for r in batch_rows if rep=='both' or r['rep']==rep]
        subset=slice(None) if rep=='both' else slice(rep,rep+1)
        n=len(selected)*64
        wall_ms=v['stats'][subset,0].sum()
        sums={k:sum(r[k] for r in selected) for k in ['logical','same_page','covered','hits','direct_hits',*COLUMNS] if k not in ('peak_pins','max_extra_ticks')}
        fixed=[r for r in selected if r['fixed_pair']]
        lat=np.repeat([r['latency_ms'] for r in selected],64)
        aux={k:int(v['extra'][subset,j].max() if k.startswith('peak_') else v['extra'][subset,j].sum())
             for j,k in enumerate(EXTRA)}
        summary.append(dict(collection=collection,arm=arm,rep=rep,queries=n,ms=wall_ms,qps=1000*n/wall_ms,
                            p99_ms=np.percentile(lat,99),mean_ms=lat.mean(),**sums,**aux,
                            fixed_opportunities=sum(r['covered'] for r in fixed),
                            fixed_hits=sum(r['direct_hits'] for r in fixed),
                            peak_pins=max(r['peak_pins'] for r in selected),
                            max_extra_us=max(r['max_extra_ticks'] for r in selected)/sr.US,
                            mean_pin_us=sums['extra_slot_ticks']/sr.US/max(1,sums['pinned_sources']),
                            extra_slot_ms=sums['extra_slot_ticks']/sr.HZ,
                            time_avg_extra_pages=sums['extra_slot_ticks']/sr.HZ/wall_ms,
                            physical_slot_ms=sums['physical_slot_ticks']/sr.HZ,
                            reserved_slot_ms=sum(r['reserved_slot_ms'] for r in selected),
                            slot_block_ms=v['stats'][subset,2].sum(),
                            peak_reserved_pages=int(v['stats'][subset,6].max())))
    return batch_rows,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['bindings','measure'])
    p.add_argument('out',type=Path)
    p.add_argument('--bindings',type=Path)
    p.add_argument('--scores',type=Path)
    a=p.parse_args()
    cfg=json.loads((EXP/'configs/paired.json').read_text())
    settings=dict(bank_policy='fifo',arms=list(POLICIES),submit_grain=262144,score_slab_pages=sr.old.GRAIN,
                  qd=20000,channels=16,dies_per_channel=4,banks_per_die=16,pages_per_bank_block=256,
                  sense_us=20,window=2,batch=64,queries_per_pass=1024,passes=2,page_bytes=4096)
    check(all(cfg.get(k)==val for k,val in settings.items()),'configuration differs from frozen E032 geometry or arms')
    check(a.phase=='bindings' or (a.bindings and a.scores),'measure requires completed binding and score receipts')
    if a.phase=='measure':
        scores=a.scores.resolve()
        sr.old.archived_sha(scores/'scores.csv')
        sr.old.archived_sha(scores/'scores.json')
        evidence=json.loads((scores/'scores.json').read_text())
        check(evidence['all_distance_bits_match'] and evidence['all_ordered_keys_match'] and
              evidence['batches']==32 and evidence['candidate_distances_per_arm']==80_870_579 and
              evidence['ordered_queries_per_arm']==2048,'incomplete functional comparison')
        for arm in ('issue','publish'):
            for label in ('first','confirm'):
                name=f'{arm}_{label}'
                digest=sr.old.archived_sha((a.bindings/f'{name}-hits.i64').resolve())
                check(evidence['binding_sha256'][name]==digest,'score check used a different live binding plan')
        score_meta=json.loads((a.scores.parent/'run.json').read_text())
        check(score_meta['experiment_id']=='E034','expected E034 score run')
    path=pinned_input(E032/'results/scores-bounded-001/raw/commands.bin')
    cuts,pages,refs,widths,_,_=sr.old.data()
    commands=bank32.read_commands(path,pages,widths,cuts)
    opps=pair_opportunities(cuts,pages,commands)
    all_rows,summary=[],[]
    with TemporaryDirectory() as build:
        lib=kernel(Path(build))
        for label in ('first','confirm'):
            baseline_values=baseline(label)
            # Binding generation exposes no performance summaries. The measured
            # runs below repeat causality and compare bindings against those scored.
            for arm in (['issue','publish'] if a.phase=='bindings' else POLICIES):
                result,hits,revoked=simulate(lib,baseline_values,arm,commands,refs,widths,opps,cuts)
                name=f'{arm}_{label}-hits.i64'
                if a.phase=='bindings':
                    with (a.out/name).open('xb') as f:
                        hits.tofile(f)
                    with (a.out/f'{arm}_{label}-revoked.i64').open('xb') as f:
                        revoked.tofile(f)
                else:
                    if arm!='off':
                        digest=sr.old.archived_sha((a.bindings/name).resolve())
                        check(sha256(hits).hexdigest()==digest,'post-score live aliases changed')
                        eviction_digest=sr.old.archived_sha((a.bindings/f'{arm}_{label}-revoked.i64').resolve())
                        check(sha256(revoked).hexdigest()==eviction_digest,'post-score evictions changed')
                    with (a.out/f'{label}-{arm}.npz').open('xb') as f:
                        np.savez_compressed(f,**result)
                    rows,metrics=reports(label,arm,result,hits,cuts,commands,opps)
                    all_rows.extend(rows)
                    summary.extend(metrics)
                print(label,arm,a.phase,'complete',flush=True)
    if a.phase=='measure':
        csv_write(a.out/'batches.csv',all_rows)
        csv_write(a.out/'passes.csv',summary)
        csv_write(a.out/'opportunities.csv',opps)


if __name__=='__main__':
    main()
