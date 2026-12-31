"""Separate the original opportunity denominator, slot retention and elapsed-time differences."""
import argparse
import csv
from pathlib import Path
from statistics import mean

EXPERIMENT=Path(__file__).resolve().parents[1]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, values):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,values[0].keys())
        writer.writeheader()
        writer.writerows(values)


def summarize(raw, out):
    passes=rows(raw/'passes.csv')
    batches=rows(raw/'batches.csv')
    index={(r['collection'],r['rep'],r['arm']):r for r in passes}
    assert len(index)==len(passes)==18
    output=[]
    for r in passes:
        if r['arm']=='off':
            continue
        old=index[r['collection'],r['rep'],'off']
        off=lambda k:float(old[k])
        on=lambda k:float(r[k])
        gain_ms=off('ms')-on('ms')
        assert int(r['hits'])==int(old['physical_reads'])-int(r['physical_reads'])
        assert int(r['hits'])==int(r['resident_hits'])+int(r['inflight_hits'])
        assert int(r['saved_bytes'])==int(old['wire_bytes'])-int(r['wire_bytes'])
        n_queries=int(r['queries'])
        fixed=[b for b in batches if b['collection']==r['collection'] and b['arm']==r['arm']
               and (r['rep']=='both' or b['rep']==r['rep']) and int(b['fixed_pair'])]
        fixed_all=sum(int(b['hits']) for b in fixed)
        assert sum(int(b['direct_hits']) for b in fixed)==int(r['fixed_hits'])
        output.append(dict(collection=r['collection'],rep=r['rep'],arm=r['arm'],
            fixed_hits=int(r['fixed_hits']),fixed_opportunities=int(r['fixed_opportunities']),
            fixed_all_hits=fixed_all,fixed_wider_root_only_hits=fixed_all-int(r['fixed_hits']),
            fixed_capture_pct=100*on('fixed_hits')/on('fixed_opportunities'),
            fixed_hit_pct_of_all_reads=100*on('fixed_hits')/on('logical'),
            all_hits=int(r['hits']),all_direct_hits=int(r['direct_hits']),
            wider_root_only_hits=int(r['hits'])-int(r['direct_hits']),
            all_opportunities=int(r['covered']),all_direct_capture_pct=100*on('direct_hits')/on('covered'),
            read_reduction_pct=100*on('hits')/on('logical'),avoided_bytes=int(r['saved_bytes']),
            inflight_hits=int(r['inflight_hits']),resident_hits=int(r['resident_hits']),
            pinned_sources=int(r['pinned_sources']),pin_ms_pages=on('extra_slot_ms'),
            average_pin_ms=on('mean_pin_us')/1000,max_pin_ms=on('max_extra_us')/1000,
            avg_extra_pages=on('time_avg_extra_pages'),max_extra_pages=int(r['peak_pins']),
            slot_ms_delta=on('physical_slot_ms')-off('physical_slot_ms'),
            mean_occupied_page_delta=on('physical_slot_ms')/on('ms')-off('physical_slot_ms')/off('ms'),
            max_physical_pages=int(r['peak_physical_pages']),capacity_pages=int(r['peak_reserved_pages']),
            qps_off=off('qps'),qps_on=on('qps'),qps_change_pct=100*(on('qps')/off('qps')-1),
            p99_off_ms=off('p99_ms'),p99_on_ms=on('p99_ms'),
            p99_saved_us=(off('p99_ms')-on('p99_ms'))*1000,
            wall_saved_us_per_batch=gain_ms*1000/(n_queries/64)))
    save(out/'paired.csv',output)
    tails=[]
    for label in ('first','confirm'):
        for arm in ('off','issue','publish'):
            group=[r for r in batches if r['collection']==label and r['arm']==arm]
            worst=max(group,key=lambda r:float(r['latency_ms']))
            assert len(group)==32
            tails.append(dict(collection=label,arm=arm,slowest_batch=worst['batch'],
                              p99_ms=worst['latency_ms'],mean_ms=mean(float(r['latency_ms']) for r in group)))
    save(out/'tail.csv',tails)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path,default=EXPERIMENT/'analysis',nargs='?')
    args=p.parse_args()
    summarize(args.raw,args.out)
