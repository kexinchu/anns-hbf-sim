"""Check E031 calibration, true serial GPU dispatch, costs and optional per-page credit replay."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from heap import EXP,H,compile_heap,inputs,replay_heap,ticks

GR=(0,65536,131072,262144,524288)
RATE=14.56128/67
ANCHOR=EXP/'E030_spann-fused-submit/results/confirm-indexed-001/raw'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def calibration(raw):
    records=rows(raw/'timing.csv')
    times={(int(r['batch']),int(r['trial']),int(r['grain'])):r for r in records}
    releases=defaultdict(list)
    for r in rows(raw/'releases.csv'):
        releases[int(r['batch']),int(r['trial']),int(r['grain'])].append(r)
    count=len(times)//(32*5)
    assert count>0 and len(times)==len(records)==count*32*5 and set(times)==set(releases)
    calibrated={}
    with np.load(EXP/'E025_shared-page/results/gpu-001/raw/trace.npz') as archive:
        counts=np.diff(archive['cuts'])
    for b,n in enumerate(counts):
        for g in GR:
            term=list(range(g,int(n),g))+[int(n)] if g else [int(n)]
            diffs=[];relative=[];leads=[];prod=[];start=[];stamped=[];tails=[];inside=[];old=[]
            for t in range(count):
                r=times[b,t,g]
                ordered=sorted(releases[b,t,g],key=lambda x:int(x['ordinal']))
                assert [int(x['ordinal']) for x in ordered]==list(range(len(term)))
                assert [int(x['start_page']) for x in ordered]==[0]+term[:-1]
                assert [int(x['end_page']) for x in ordered]==term
                ts=np.array([float(x['ready_us']) for x in ordered])
                assert ts[0]>0 and np.all(np.diff(ts)>0)
                assert all(x['epoch']==r['epoch'] for x in ordered)
                stamp=np.array([int(x['stamp_ns']) for x in ordered],'i8')
                start_ns,last,end_ns=[int(r[k]) for k in ('start_ns','last_ready_ns','graph_end_ns')]
                assert 0<start_ns<stamp[0]<=last==stamp[-1]<=end_ns
                np.testing.assert_array_equal(ts,(stamp-start_ns)/1000)
                assert float(r['graph_end_us'])==(end_ns-start_ns)/1000
                assert int(r['graph_end_same_tick'])==int(last==end_ns)
                np.testing.assert_allclose([float(r['first_us']),float(r['last_ready_us'])],
                                           ts[[0,-1]],atol=.01,rtol=0)
                clock=float(r['production_event_us'])
                assert clock>0 and float(r['event_us'])>0
                prod.append(clock);start.append(float(r['first_us']));stamped.append(float(r['event_us']))
                diffs.append(clock-float(times[b,t,0]['production_event_us']))
                whole=times[b,t,0]
                end=float(r['graph_end_us'])
                whole_end=float(whole['graph_end_us'])
                assert end>=ts[-1]>0 and whole_end>=float(whole['last_ready_us'])
                share=clock*(ts[-1]-ts)/end
                tail=clock*(end-ts[-1])/end
                paired_tail=float(whole['production_event_us'])*(whole_end-float(whole['last_ready_us']))/whole_end
                extra=max(tail-paired_tail,0)
                relative.append(share+extra)
                tails.append(tail-paired_tail); inside.append(share); old.append(clock*(ts[-1]-ts)/ts[-1])
                leads.append(ts[-1]-ts)
            calibrated[b,g]=dict(delta=np.median(diffs),calibrated=np.median(relative,axis=0),
                                 raw=np.median(leads,axis=0),prod=np.median(prod),first=np.median(start),
                                 event=np.median(stamped),tail=np.median(tails),clamps=int(np.sum(np.asarray(tails)<0)),inside=np.median(inside,axis=0),
                                 old=np.median(old,axis=0))
    return calibrated,count


def dispatch(meta,log):
    # Receive-ready slabs remain in batch order; a ready slab has priority
    # over admitting another producer on the one non-preemptive GPU.
    ordered=np.vstack([log[log[:,0]==i] for i in meta[:,0]])
    assert np.array_equal(ordered[:,1],np.tile([0,1],16))
    a,z=ordered[::2],ordered[1::2]
    eligible=np.maximum(a[:,6],z[:,6])
    readiness=np.column_stack((a[:,6],eligible)).ravel()
    order=np.argsort(readiness,kind='stable')
    np.testing.assert_array_equal(log,ordered[order])
    np.testing.assert_array_equal(ticks(a[:,2]),np.r_[0,0,np.sort(ticks(z[:,10]))[:-2]])
    now=0;batch=0
    for slot,s in zip(order,log):
        ready=int(ticks(readiness[slot]))
        while batch<16 and ticks(a[batch,2])<=now<ready:
            assert ticks(a[batch,3])==now
            now+=int(np.floor(meta[batch,4]*H+.5));batch+=1
        assert ticks(s[7])==max(now,ready)
        assert abs(ticks(s[11])-ticks(s[7])+now)<=1
        now=int(ticks(s[10]))
    assert batch==16
    return z[:,10]-a[:,2],now/H,ordered


def verify(raw, experiment, fn, selected):
    gpu,ntrials=calibration(raw)
    anchor=json.loads((experiment/'replay_manifest.json').read_text())['anchor']
    assert anchor in ('graph_end','last_ready')
    lead_field='calibrated' if anchor=='graph_end' else 'old'
    gates=defaultdict(list)
    for r in rows(experiment/'gates.csv'):
        gates[r['scenario'],int(r['grain']),int(r['rep'])].append(r)
    passed={(r['scenario'],int(r['grain']),r['rep']):r for r in rows(experiment/'passes.csv')}
    src=EXP/'E025_shared-page/results/gpu-001/raw/counts.csv'
    counts=sorted((r for r in rows(src) if r['mode']=='base'),key=lambda r:(int(r['b']),int(r['j'])))
    expected={k:np.array([int(r[k]) for r in counts]).reshape(2,32) for k in ('records','pages','span_rows','rows')}
    assert len(passed)==2*5*3
    result={}
    heap_results=[]
    with np.load(experiment/'timeline.npz') as timeline, np.load(ANCHOR/'timeline.npz') as orig:
        base=orig['projected_span_meta']; work=orig['projected_span_work']
        for scenario in ('held','early'):
            for g in GR:
                tag=f'{scenario}_{g}'
                meta=timeline[tag+'_meta']
                np.testing.assert_array_equal(np.delete(meta,4,1),np.delete(base,4,1))
                np.testing.assert_array_equal(timeline[tag+'_work'],work)
                if (scenario,g)==('held',0):
                    for k in ('','_stat','_meter','_meta','_work'):
                        np.testing.assert_array_equal(timeline[tag+k],orig['projected_span'+k])
                delta=np.array([gpu[b,g]['delta'] for b in range(32)])
                np.testing.assert_allclose((meta[:,4]-base[:,4])*1000,delta*RATE)
                lat=[];duration=[];active=[];contention=[]
                for rep in (0,1):
                    bs=slice(16*rep,16*rep+16); ss=slice(32*rep,32*rep+32)
                    log=timeline[tag][ss]; st=timeline[tag+'_stat'][rep]
                    rx=timeline[tag+'_score_rx_ticks'][ss]
                    fr=timeline[tag+'_front_rx_ticks'][bs]
                    ordered_gates=sorted(gates[scenario,g,rep],key=lambda x:(int(x['batch']),int(x['ordinal'])))
                    batch_latency,ms,ordered=dispatch(meta[bs],log)
                    np.testing.assert_array_equal(ordered[:,14],expected['pages'][rep])
                    np.testing.assert_array_equal(ordered[:,15],expected['records'][rep])
                    idx=np.array([2*list(meta[bs,0]).index(s[0])+int(s[1]) for s in log])
                    np.testing.assert_allclose((log[:,8]-log[:,7])*H,ticks(work[ss,0][idx]),atol=2,rtol=0)
                    np.testing.assert_allclose((log[:,10]-log[:,9])*H,ticks(work[ss,2][idx]),atol=2,rtol=0)
                    f,busy=ticks(log[:,16]),ticks(log[:,17])
                    penalty=np.floor(.5+(1.-f/busy)*rx).astype('i8')
                    np.testing.assert_array_equal(ticks(log[:,12]),penalty)
                    assert np.max(np.abs(ticks(log[:,9]-log[:,8])-f-penalty))<=2
                    issued=[];ready=[]
                    for b in range(bs.start,bs.stop):
                        items=[r for r in ordered_gates if int(r['batch'])==b]
                        cal=gpu[b,g]
                        n=int(meta[b,1])
                        ends=list(range(g,n,g))+[n] if g else [n]
                        assert len(items)==len(ends)
                        front=ticks(ordered[2*(b%16),3])
                        lead=(RATE*cal[lead_field]+(base[b,7]*1000 if scenario=='early' else 0))*3_000_000
                        front_ticks=int(np.floor(meta[b,4]*H+.5))
                        delay=front_ticks-np.floor(lead+.5).astype('i8')
                        for j,r in enumerate(items):
                            assert int(r['ordinal'])==j and int(r['end_page'])==ends[j]
                            assert int(r['start_page'])==(ends[j-1] if j else 0)
                            gate=int(r['ready_tick']); first=int(r['first_issue_tick']); last=int(r['last_issue_tick'])
                            assert front<=gate<=first<=last and abs(gate-front-delay[j])<=1
                            assert int(r['gpu_available_tick'])==front+front_ticks
                            assert int(r['ready_delay_tick'])==gate-front
                            for field,want in dict(raw_lead_us=cal['raw'][j],prod_lead_us=cal[lead_field][j],
                                                   producer_delta_us=cal['delta'],within_graph_us=cal['inside'][j],
                                                   graph_end_lead_us=cal['calibrated'][j],last_ready_lead_us=cal['old'][j],
                                                   signed_tail_delta_us=cal['tail'],tail_clamped_trials=cal['clamps']).items():
                                np.testing.assert_allclose(float(r[field]),want,atol=1e-8)
                            if j: assert previous<=first
                            previous=last
                            if not j:
                                assert ticks(ordered[2*(b%16),5])==first
                                ready.append((gate-front)/3e6);issued.append((first-front)/3e6)
                    assert ms==st[0] and round(st[9]*H)==int(expected['span_rows'][rep].sum())*1024
                    assert st[8]==expected['pages'][rep].sum() and st[7]==20_000 and st[6]==1048576
                    lat.append(batch_latency);duration.append(ms);active.append(st[1]);contention.append(penalty.sum()/3e6)
                    m=passed[scenario,g,str(rep)]
                    for field,val in dict(first_ready_us=np.mean(ready),first_issue_us=np.mean(issued),
                         first_backpressure_us=np.mean(issued)-np.mean(ready),score_rx_overlap_us=rx.sum()/3e6/16,
                         front_rx_overlap_us=fr.sum()/3e6/16).items():
                        np.testing.assert_allclose(float(m[field]),val,rtol=1e-10,atol=1e-8)
                    if selected==(scenario,g):
                        heap_results.append(replay_heap(fn,inputs(rep),meta[bs],log,st,ordered_gates,rx,fr))
                for key,reps in [('0',[0]),('1',[1]),('both',[0,1])]:
                    m=passed[scenario,g,key]
                    num=len(reps)*1024
                    total=sum(duration[x] for x in reps); act=sum(active[x] for x in reps)
                    v=np.concatenate([lat[x] for x in reps]); useful=expected['rows'][reps].sum()*1024
                    vals=dict(ms=total,qps=num*1000/total,mean_ms=v.mean(),p99_ms=np.percentile(np.repeat(v,64),99),
                              inflight_pct=act*100/total,pages=expected['pages'][reps].sum(),
                              wire_bytes=expected['span_rows'][reps].sum()*1024,scored=expected['records'][reps].sum(),
                              useful_bytes=useful,useful_gbs=useful/total/1e6,useful_active_gbs=useful/act/1e6,
                              contention_us=sum(contention[x] for x in reps)/(16*len(reps)),recall=9735/10240)
                    for field,val in vals.items():
                        np.testing.assert_allclose(float(m[field]),val,rtol=2e-12,atol=1e-8,err_msg=field)
                    assert int(m['memory_bytes'])<=7*2**30 and vals['mean_ms']<10
                    if key=='both':
                        result[tag]={k:float(m[k]) for k in ('qps','p99_ms','mean_ms','first_ready_us','first_issue_us','first_backpressure_us','front_rx_overlap_us','contention_us','score_slowdown_pct')}
    return dict(trials=ntrials,metrics=result,heap=heap_results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpu',type=Path)
    p.add_argument('replay',type=Path)
    p.add_argument('--heap-grain',type=int,choices=GR)
    p.add_argument('--scenario',choices=('early','held'),default='early')
    a=p.parse_args()
    with TemporaryDirectory() as tmp:
        selection=(a.scenario,a.heap_grain)
        fn=compile_heap(tmp) if a.heap_grain is not None else None
        print(json.dumps(verify(a.gpu,a.replay,fn,selection),indent=2))
