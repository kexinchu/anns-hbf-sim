"""Schedule the frozen native CUDA intervals on one or two FCFS engines and replay HBF."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = HERE.parent / "laion-query-arrivals"
impl = importlib.util.spec_from_file_location("query_arrivals", REF / "replay.py")
ref = importlib.util.module_from_spec(impl)
impl.loader.exec_module(ref)


def phases(q):
    native = q.spec["gpu_calls_ps"]
    runs = [native[:2], native[2:]] if q.name == ref.IVF else [native[:2]] + [
        native[i:i+3] for i in range(2,len(native),3)]
    assert [sum(part) for part in runs] == q.spec["gaps"]
    return runs


def drive(media, qs, base, lanes, log_dir, label):
    runs = {q.name:phases(q) for q in qs}
    waiting, active, hbf, jobs = deque(), {}, {}, []
    # All test queries arrive simultaneously, listed in FCFS tie order.
    def enqueue(q, slot, rel):
        waiting.append((q,slot,rel))
    for q in qs:
        assert q.start == 0
        enqueue(q,0,0)
    tag = 0
    checked = 0
    ledger = log_dir/(label+"-pages.tsv.gz")
    with gzip.open(ledger,"wt") as logfile:
        logfile.write("tag\tquery\tround\tpage\tready_ps\tsha256\n")
        while any(q.done is None for q in qs) or active or hbf or waiting:
            now = media.now
            for lane in sorted(list(active)):
                end,q,slot = active[lane]
                if end > now: continue
                assert end == now
                del active[lane]
                if slot+1 < len(runs[q.name][q.phase]):
                    enqueue(q,slot+1,now)
                elif q.phase==len(q.spec["groups"]):
                    q.done=now
                else:
                    pages=q.group()
                    assert not any(other is q for other in hbf.values())
                    q.timeline.append(dict(round=q.phase,tag=tag,offered_ps=now,pages=len(pages)))
                    media.send(f"OFFER {tag} {len(pages)} " + " ".join(f"{p*ref.PAGE} {ref.PAGE}" for p in pages))
                    assert media.receive()==["OFFER",str(tag),str(now)]
                    hbf[tag]=q
                    tag+=1
            for lane in range(lanes):
                if lane in active or not waiting: continue
                q,slot,rel=waiting.popleft()
                length=runs[q.name][q.phase][slot]
                end=now+length
                jobs.append(dict(query=q.name,round=q.phase,slot=slot,release_ps=rel,start_ps=now,
                                 duration_ps=length,end_ps=end,lane=lane))
                active[lane]=(end,q,slot)
            if not (active or hbf or waiting): break
            deadline=min((row[0] for row in active.values()),default=None)
            media.send("POLL "+("NEXT" if deadline is None else str(deadline)))
            completed=set()
            records=[]
            while True:
                f=media.receive()
                if f[0]=="POLL":
                    tick,count=map(int,f[1:])
                    assert len(records)==count and now<=tick and (deadline is None or tick<=deadline)
                    assert count or tick==deadline
                    assert all(ready==tick for ready in records)
                    media.now=tick
                    break
                assert len(f)==6 and f[0]=="ASYNC-PAGE"
                group,address,size,ready=map(int,f[1:5])
                page,offset=divmod(address,ref.PAGE)
                q=hbf[group]
                assert offset==0 and size==ref.PAGE and page in q.pending
                data=bytes.fromhex(f[5])
                assert data==base[2*page:2*page+2].tobytes()
                q.received[page]=data
                q.pending.remove(page)
                q.timeline[-1].setdefault("first_page_ps",ready)
                logfile.write(f"{group}\t{q.name}\t{q.phase}\t{page}\t{ready}\t{hashlib.sha256(data).hexdigest()}\n")
                records.append(ready)
                if not q.pending: completed.add(group)
                checked+=1
            for group in sorted(completed):
                q=hbf.pop(group)
                q.finish_group(media.now)
                # finish_group verifies the delivered data, next beam and top-k.
                # The scheduled tail below replaces its independent completion prediction.
                q.done=None
                enqueue(q,0,media.now)
    # Verify event schedules independently from dispatch. Rebuild the available
    # service times using a min-heap and the recorded ready queue sequence.
    import heapq
    idle=[0]*lanes
    for i,row in enumerate(jobs):
        if i: assert row["release_ps"]>=jobs[i-1]["release_ps"]
        start=max(heapq.heappop(idle),row["release_ps"])
        assert start==row["start_ps"]
        heapq.heappush(idle,start+row["duration_ps"])
    results={}
    for q in qs:
        mine=[j for j in jobs if j['query']==q.name]
        for phase,native in enumerate(runs[q.name]):
            selected=[j for j in mine if j['round']==phase]
            release=q.start if phase==0 else q.timeline[phase-1]['last_page_ps']
            for slot,(j,t) in enumerate(zip(selected,native,strict=True)):
                assert j['slot']==slot and j['release_ps']==release and j['duration_ps']==t
                release=j['end_ps']
            assert release==(q.done if phase==len(q.timeline) else q.timeline[phase]['offered_ps'])
        work=sum(q.spec['gpu_calls_ps'])
        wait=sum(j['start_ps']-j['release_ps'] for j in mine)
        page_wait=sum(g['last_page_ps']-g['offered_ps'] for g in q.timeline)
        assert q.done-q.start == work+wait+page_wait
        answer=q.sorted_ids()[:10]
        assert answer==q.spec['answer'] and set(answer)==set(q.truth)
        results[q.name]=dict(response_ps=q.done-q.start,service_ps=work,gpu_queue_wait_ps=wait,
                             page_wait_ps=page_wait,answer=answer,rounds=len(q.timeline),timeline=q.timeline)
    return dict(queries=results,checked_pages=checked,gpu_schedule=jobs,schedule_checked=True,
                arrival_order=[q.name for q in qs],page_evidence=ledger.name)


def case(params):
    archive, server, image, out, x, lanes, order=params
    label=f"{order}-{lanes}lane-x{x}"
    spec,_=ref.inputs(archive,ROOT/"build/hbf-ftl-audit/laion-cuda-physical-verified",HERE.parent/"laion-cecc")
    def load(p):return np.load(archive/p,mmap_mode='r')
    base,graph,query,truth=map(load,('data/base.npy','graph-v1/graph.npy','graph-v1/query.npy','graph-v1/truth.npy'))
    names=[ref.IVF,ref.GRAPH] if order=='ivf-first' else [ref.GRAPH,ref.IVF]
    qs=[ref.Query(n,0,spec[n],query[spec[n]['qid']],graph,truth[spec[n]['qid']]) for n in names]
    with tempfile.TemporaryDirectory() as tmp:
        trace=Path(tmp)/'trace'
        with ref.AddressMedia(server,(image/'full.pages',image/'full.payload'),ref.TIMING,x,x>0,trace) as media:
            assert media.inventory()['live']==1984
            result=drive(media,qs,base,lanes,out,label)
            media.command('DRAIN')
            result.update(rd=media.physical_counts(),maintenance=media.counts())
        physical,pressure=ref.trace_counts(trace,x)
        assert physical==result['rd'] and pressure['migration_commits']==result['maintenance']['refreshes']
    if lanes==2:
        orig=json.loads((REF/f"simultaneous-x{x}.json").read_text())
        for name,d in result['queries'].items():
            assert d['response_ps']==orig['queries'][name]['response_ps']
            assert d['page_wait_ps']==orig['queries'][name]['media_wait_ps']
            for current,prior in zip(d['timeline'],orig['queries'][name]['timeline'],strict=True):
                assert all(current[k]==prior[k] for k in ('round','offered_ps','last_page_ps','first_page_ps','pages'))
    result.update(lanes=lanes,threshold=x,server_sha256=ref.sha256(server),
                  frozen_timing_sha256=ref.sha256(REF/'frozen-cuda-timing.json'))
    (out/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(label,{k:v['response_ps'] for k,v in result['queries'].items()},result['checked_pages'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-open-dec2ba91')
    parser.add_argument('--image',type=Path,default=ROOT/'build/hbf-ftl-audit/query-open-scratch')
    parser.add_argument('--archive',type=Path,default=ROOT/'build/laion-ivf')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    check=json.loads((REF/'result.json').read_text())
    assert ref.sha256(args.server)==check['binary_sha256']
    tasks=[(args.archive,args.server,args.image,args.out,x,l,o) for x in (0,261)
           for l,o in ((2,'ivf-first'),(1,'ivf-first'),(1,'graph-first'))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:list(pool.map(case,tasks))
