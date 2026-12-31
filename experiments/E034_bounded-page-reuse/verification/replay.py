"""Independently check adjacent coverage, eligibility, credits, and all counterfactual senses."""
import argparse
import csv
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from opportunities import E032, EXPERIMENTS, fields, load_trace, opportunity_rows

HERE = Path(__file__).resolve().parent
E034 = HERE.parent
HZ_MS = 3_000_000_000
SLAB = 524288
METRICS = "reads bytes hits flight resident extended_roots extended_slot_ticks max_extension occupied_slot_ticks peak_slots peak_leases peak_pins inspected provisional consumed evicted peak_pending evicted_roots evicted_ticks early_flight early_resident expired min_lag total_lag max_lag".split()
sys.path.insert(0,str(EXPERIMENTS/'E031_spann-segment-submit/verification'))
from heap import ticks
import importlib.util
dispatch_spec = importlib.util.spec_from_file_location("dispatch_oracle",EXPERIMENTS/"E031_spann-segment-submit/verification/replay.py")
dispatcher = importlib.util.module_from_spec(dispatch_spec)
dispatch_spec.loader.exec_module(dispatcher)


def compile_heap(tmp):
    so = Path(tmp)/'lifetime.so'
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',
                    str(HERE/'lifetime_heap.cpp'),'-o',str(so)],check=True)
    lib = C.CDLL(str(so))
    p = C.c_void_p
    lib.audit_clock.argtypes=[C.c_int]*3+[p]*4+[C.c_int]*2+[p]*2+[C.c_int]+[p]*2+[C.c_int,p,C.c_int,p,C.c_int]+[p]*5
    lib.audit_clock.restype=None
    return lib.audit_clock


def replay(fn,enabled,base,cuts,pg,first,width,grain,ends,gates,slabs,releases,witness,revoked=(),probes=()):
    arrays = [np.ascontiguousarray(x,dtype=t) for x,t in [
        (cuts,"i4"), (pg,"i4"), (first,"u1"), (width,"u1"), (ends,"i4"), (gates,"i8"),
        (slabs,"i4"), (releases,"i8"), (witness,"i8"), (revoked,"i8"), (probes,"i8")]]
    bounds,page,begin,length,range_ends,ready,slab_ends,release,hits,evictions,probe_at = arrays
    assert range_ends[0]==slab_ends[0]==0
    assert len(ready)+1==len(range_ends) and len(release)+1==len(slab_ends)
    assert len(page)==len(begin)==len(length)==range_ends[-1]==slab_ends[-1]==bounds[-1]
    assert hits.size==len(hits)*8
    assert (np.diff(ready)>=0).all() and (np.diff(bounds)>0).all()
    issued=np.zeros((len(ready),2),'i8')
    group_done=np.zeros(len(release),'i8')
    counts=np.zeros(len(METRICS),'i8')
    writes=np.zeros_like(probe_at)
    p=lambda a:a.ctypes.data
    fn(enabled,base,len(bounds)-1,p(bounds),p(page),p(begin),p(length),grain,len(ready),
       p(range_ends),p(ready),len(release),p(slab_ends),p(release),len(hits),p(hits),
       len(evictions),p(evictions),len(probe_at),p(probe_at),p(writes),p(issued),p(group_done),p(counts))
    result=dict(zip(METRICS,map(int,counts),strict=True))
    if len(probe_at): result['writes']=writes
    return issued,group_done,result


def micro(fn):
    ack=60_000_000+4*(16_000+1_024)
    end=300_000_000
    release=ack+10
    # In-flight hit, completed live hit, expired owner, noncovered right edge,
    # different channel, distinct owner released after dependent (zero overhold).
    for lookup,page,first,width,hit,reverse in [(1,0,2,1,1,False),(ack+5,0,0,4,1,False),
            (release+1,0,0,4,0,False),(1,0,0,4,0,False),(1,1,0,4,0,False),
            (1,0,2,2,1,True)]:
        source_width=3 if not hit and lookup==1 and page==0 else 4
        source_release,dependent_release=(end,release) if reverse else (release,end)
        witness=[[1,0,0,lookup,ack,source_release,source_release,dependent_release]] if hit else []
        if source_width==3:
            # [1,4) cannot satisfy [0,4).
            source_start=1
        else:
            source_start=0
        gates,ready,c=replay(fn,1,0,[0,1,2],[0,page],[source_start,first],
                              [source_width,width],1,[0,1,2],[0,lookup],[0,1,2],
                              [source_release,dependent_release],np.array(witness,dtype='i8').reshape(-1,8))
        assert c['reads']==2-hit and c['hits']==hit and c['extended_roots']==(hit and not reverse)
        assert c['extended_slot_ticks']==(max(dependent_release-source_release,0) if hit else 0)
        assert c['flight']==(hit and lookup<ack) and c['resident']==(hit and lookup>ack)
        assert gates[0,0]==0 and gates[1,0]==lookup
        if hit: assert ready[1]==max(ack,lookup)
    # Two full logical slabs. The target prefix sees physical page 2, retains
    # it before reserving a slab, then either attaches to it or evicts the
    # sole speculative reader under pressure from an earlier nonalias miss.
    releases=[180_000_000,250_000_000,275_000_000,350_000_000]
    for early,revocation in [(True,False),(False,True)]:
        pages=[2,9,2,8] if early else [2,9,1,2]
        hit=[[2,0,0,1,60_017_024,releases[0],releases[0],releases[2]]] if early else []
        revoked=[[3,0,0,1,60_017_024,releases[0],releases[0]]] if revocation else []
        _,_,c=replay(fn,2,0,[0,2,4],pages,[0]*4,[1]*4,1,[0,2,4],[0,1],
                     [0,1,2,3,4],releases,np.array(hit,'i8').reshape(-1,8),revoked)
        assert c['provisional']==1 and c['consumed']==early and c['evicted']==revocation
        assert c['hits']==early and c['early_flight']==early and c['reads']==4-early
        assert c['extended_roots']==1 and c['peak_slots']==2
        assert c['extended_slot_ticks']==(releases[2]-releases[0] if early else 0)
    # The middle reader releases first. Its original root is still resident
    # and has a wider range than this intermediate logical reader.
    releases=[260_000_000,90_000_000,300_000_000]
    h=[[1,0,0,1,ack,releases[0],releases[0],releases[1]],
       [2,1,0,100_000_000,ack,releases[0],releases[1],releases[2]]]
    for mode in [1,2]:
        _,_,c=replay(fn,mode,0,[0,1,2,3],[0]*3,[0,1,0],[4,1,4],1,[0,1,2,3],
                     [0,1,100_000_000],[0,1,2,3],releases,np.array(h,'i8'))
        assert c['hits']==2 and c['reads']==1 and c['extended_slot_ticks']==40_000_000
    return "in-flight, resident, stale, noncovered, different channel, reversed release, doorbell overhold, bounded eviction, wider-root chain"


def saved(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def audit(data, binding, baseline, name, fn):
    cuts, commands=load_trace()
    pairs=opportunity_rows(cuts,commands)
    results = []
    with (data/'passes.csv').open() as f:
        reports={(r['arm'],r['rep']):r for r in csv.DictReader(f) if r['collection']==name}
    for mode,arm in enumerate(['off','issue','publish']):
        if mode:
            actual=np.fromfile(binding/f'{arm}_{name}-hits.i64','<i8').reshape(-1,8)
            removed=np.fromfile(binding/f'{arm}_{name}-revoked.i64','<i8').reshape(-1,7)
        else:
            actual,removed=np.zeros((0,8),'i8'),np.zeros((0,7),'i8')
        assert np.all(np.diff(actual[:,0])>0)
        assert np.all(np.searchsorted(cuts,actual[:,0],side='right')-1 ==
                      np.searchsorted(cuts,actual[:,1],side='right'))
        raw=saved(data/f'{name}-{arm}.npz')
        original=saved(baseline/'timeline.npz')
        tag='fifo_262144'
        for field,suffix in [('meta','_meta'),('work','_work')]:
            np.testing.assert_array_equal(raw[field],original[tag+suffix])
        if arm=='off':
            mapping=[('log',''),('stats','_stat'),('meter','_meter'),('seen','_seen'),
                     ('score_rx','_score_rx_ticks'),('front_rx','_front_rx_ticks'),('bank','_banks')]
            for field,suffix in mapping:
                np.testing.assert_array_equal(raw[field],original[tag+suffix],err_msg=f'off {field} vs E032')
        with (baseline/'gates.csv').open() as f:
            old_gates=[g for g in csv.DictReader(f) if g['bank_mode']=='fifo' and int(g['grain'])==262144]
        for rep in range(2):
            sl=slice(rep*16,(rep+1)*16); sc=slice(rep*32,(rep+1)*32)
            log,meta=raw['log'][sc],raw['meta'][sl]
            latency,wall,ordered=dispatcher.dispatch(meta,log)
            start=int(cuts[rep*16]); stop=int(cuts[(rep+1)*16])
            bounds=cuts[rep*16:(rep+1)*16+1]-start
            pg,first,width=fields(commands[start:stop])
            slabs=np.empty(33,'i4');slabs[::2],slabs[1::2]=bounds,bounds[:-1]+SLAB
            expected=[g for g in old_gates if int(g['rep'])==rep]
            nrg=len(expected)
            offset=sum(int(g['rep'])<rep for g in old_gates)
            seen=raw['seen'][offset:offset+nrg]
            ends=[0]+[int(bounds[int(g['batch'])%16])+int(g['end_page']) for g in expected]
            gates=np.array([int(g['ready_delay_tick'])+int(ticks(ordered[2*(int(g['batch'])%16),3])) for g in expected])
            np.testing.assert_array_equal(gates,seen[:,0])
            hits=actual[(actual[:,0]>=start)&(actual[:,0]<stop)]
            revoked=removed[(removed[:,0]>=start)&(removed[:,0]<stop)]
            # Reconstruct physical receiver-write overlap during each measured
            # producer graph and each score core, from the independent wire FIFO.
            front=ticks(ordered[::2,3]); front_end=front+np.floor(meta[:,4]*HZ_MS+0.5).astype('i8')
            probes=np.r_[front,front_end,ticks(log[:,8]),ticks(log[:,9])]
            issued,group_ready,stats=replay(fn,mode,start,bounds,pg,first,width,SLAB,ends,gates,
                                            slabs,ticks(ordered[:,10]),hits,revoked,probes)
            writes=stats.pop('writes')
            busy_rx=writes[64:]-writes[32:64]
            np.testing.assert_array_equal(writes[16:32]-writes[:16],raw['front_rx'][sl])
            np.testing.assert_array_equal(busy_rx,raw['score_rx'][sc])
            free,busy=ticks(log[:,16]),ticks(log[:,17])
            overhead=np.floor((1.-free/busy)*busy_rx+0.5).astype('i8')
            np.testing.assert_array_equal(overhead,ticks(log[:,12]))
            assert np.max(np.abs(ticks(log[:,9]-log[:,8])-free-overhead))<=2
            np.testing.assert_array_equal(issued,seen[:,1:3])
            np.testing.assert_array_equal(group_ready,ticks(ordered[:,6]))
            assert stats['hits']==len(hits) and stats['reads']+stats['hits']==len(pg)
            assert stats['bytes']==int(raw['meter'][rep,7]) and stats['reads']==int(raw['meter'][rep,0])
            assert stats['peak_slots']<=2*SLAB and stats['peak_leases']==2
            assert np.isclose(wall,raw['stats'][rep,0],atol=1e-10,rtol=0)
            if len(hits) and not len(revoked):
                # Cross-check overhold directly from the scored witnesses. A
                # single returned page can serve multiple later consumers.
                order=np.argsort(hits[:,2],kind='stable')
                sorted_hits=hits[order]
                groups=np.r_[0,np.flatnonzero(np.diff(sorted_hits[:,2]))+1]
                last_release=np.maximum.reduceat(sorted_hits[:,7],groups)
                extension=np.maximum(last_release-sorted_hits[groups,5],0)
                assert int(extension.sum())==stats['extended_slot_ticks']
                assert int(extension.max())==stats['max_extension']
            u=raw['usage'][sl]
            np.testing.assert_array_equal([stats[k] for k in ['reads','flight','resident','bytes']],u[:,:4].sum(axis=0))
            assert int(width[hits[:,0]-start].sum())*1024==u[:,4].sum()
            assert stats['extended_roots']==u[:,5].sum() and stats['extended_slot_ticks']==u[:,6].sum()
            assert stats['max_extension']==u[:,7].max() and np.all(u[:,8]==stats['peak_pins'])
            assert stats['occupied_slot_ticks']==u[:,9].sum()
            extra='inspected provisional consumed evicted peak_slots peak_pending evicted_roots evicted_ticks early_flight early_resident'.split()
            np.testing.assert_array_equal([stats[k] for k in extra],raw['extra'][rep])
            first_indices=np.searchsorted(ends,slabs[:-1])
            np.testing.assert_array_equal(np.array(ends)[first_indices],slabs[:-1])
            leave=ticks(ordered[:,10]); enter=issued[first_indices,0]
            stats['reserved_slot_ms']=sum(int(hi-lo)*SLAB for lo,hi in zip(enter,leave,strict=True))/HZ_MS
            consumers=np.searchsorted(cuts,hits[:,0],side='right')-1
            fixed=(consumers%2)==1
            fixed_scope=[r for r in pairs if r['rep']==rep and r['disjoint_pair']]
            all_scope=[r for r in pairs if r['rep']==rep]
            for label,mask,scope in [('fixed',fixed,fixed_scope),('all',np.ones(len(hits),bool),all_scope)]:
                # Keep hit rates inside their declared parent-coverage denominator.
                a,b=(hits[mask,k]-start for k in (1,0))
                covered=(first[a]<=first[b])&(first[a]+width[a]>=first[b]+width[b])
                stats[label+'_covered_hits']=int(covered.sum())
                stats[label+'_wider_root_only_hits']=int((~covered).sum())
                stats[label+'_opportunities']=sum(r['covered'] for r in scope)
                assert stats[label+'_covered_hits']<=stats[label+'_opportunities']
            if mode != 2:
                assert stats['provisional']==stats['consumed']==stats['evicted']==0
            if mode==1 and not len(hits):
                assert stats['expired']==stats['all_opportunities']
            r=dict(collection=name,arm=arm,rep=rep,wall_ms=wall,latencies_ms=latency.tolist(),**stats)
            check_report(reports[arm,str(rep)],[r])
            results.append(r)
        check_report(reports[arm,'both'],results[-2:])
    return results


def check_report(row, passes):
    latency=np.repeat(np.concatenate([p['latencies_ms'] for p in passes]),64)
    wall=sum(r['wall_ms'] for r in passes)
    numbers=dict(ms=wall, qps=len(latency)*1000/wall, queries=len(latency), p99_ms=np.percentile(latency,99),
                 mean_ms=latency.mean(), reserved_slot_ms=sum(r['reserved_slot_ms'] for r in passes),
                 physical_slot_ms=sum(r['occupied_slot_ticks'] for r in passes)/HZ_MS,
                 extra_slot_ms=sum(r['extended_slot_ticks'] for r in passes)/HZ_MS,
                 physical_reads=sum(r['reads'] for r in passes), wire_bytes=sum(r['bytes'] for r in passes),
                 fixed_opportunities=sum(r['fixed_opportunities'] for r in passes),
                 fixed_hits=sum(r['fixed_covered_hits'] for r in passes),
                 direct_hits=sum(r['all_covered_hits'] for r in passes),
                 hits=sum(r['hits'] for r in passes), peak_pins=max(r['peak_pins'] for r in passes),
                 max_extra_us=max(r['max_extension'] for r in passes)/3_000_000)
    for k,value in numbers.items():
        np.testing.assert_allclose(float(row[k]),value,atol=1e-9,rtol=1e-13,err_msg=k)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--bindings',type=Path)
    parser.add_argument('--collection',choices=['first','confirm','both'],default='both')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        fn=compile_heap(tmp)
        print('Independent analytical microcases:',micro(fn),flush=True)
        if args.results:
            for name in (['first','confirm'] if args.collection=='both' else [args.collection]):
                earlier=E032/f'results/replay-{name}-001/raw'
                result=audit(args.results,args.bindings,earlier,name,fn)
                with (args.out/f'{name}.json').open('x') as f:
                    json.dump(result,f,indent=2)
                print(name,'all three arms pass',flush=True)
