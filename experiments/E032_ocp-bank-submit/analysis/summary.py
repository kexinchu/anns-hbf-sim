"""Assemble measured and modeled paired comparisons; keep signs and input origins."""
import argparse
import csv
import math
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw, collection):
    rows = read(raw/'passes.csv')
    records = {(r['bank_mode'],int(r['grain']),r['rep']):r for r in rows}
    if len(records)!=12 or len(rows)!=12:
        raise ValueError('four arms × three pass summaries required')
    settings = []
    differences = []
    for rep in ('0','1','both'):
        for mode in ('parallel','fifo'):
            gains = {}
            for g in (0,262144):
                row = records[mode,g,rep]
                setting = dict(collection=collection,bank_policy=mode,grain=g,rep=rep,
                               timing_source=row['timing_source'],address_source=row['command_source'])
                for field in ['queries','pages','scored','qps','ms','mean_ms','p99_ms','first_ready_us',
                              'first_accept_us','first_sense_us','first_ack_us','wall_us_per_batch',
                              'mean_bank_wait_us','bank_wait_pct','contention_us','peak_slot_pages']:
                    setting[field] = row[field]
                settings.append(setting)
            whole, part = (records[mode,g,rep] for g in (0,262144))
            for field in ('wire_bytes','pages','useful_bytes','queries','scored','max_qd','peak_slot_pages','recall'):
                assert float(whole[field])==float(part[field]), (mode,rep,field)
            for field,scale in [('wall_us_per_batch',1),('first_ready_us',1),('first_accept_us',1),
                                ('first_sense_us',1),('first_ack_us',1),('qps',-1),('p99_ms',1000)]:
                gains[field]=scale*(float(whole[field])-float(part[field]))
            gains['qps_pct']=100*gains['qps']/float(whole['qps'])
            if mode=='parallel':
                assert float(whole['mean_bank_wait_us'])==float(part['mean_bank_wait_us'])==0
                unqueued=gains
            else:
                for metric, gain in gains.items():
                    removed=unqueued[metric]-gain
                    differences.append(dict(collection=collection,rep=rep,metric=metric,
                                            parallel_gain=unqueued[metric],fifo_gain=gain,removed_by_banks=removed))
    # Check the ablation's signed effects against the separately emitted raw ledger.
    contrasts={(r['rep'],r['metric']):r for r in read(raw/'contrasts.csv')}
    for row in differences:
        if row['metric']!='qps_pct':
            assert math.isclose(float(contrasts[row['rep'],row['metric']]['gain_removed_by_fifo']),
                                row['removed_by_banks'],rel_tol=1e-10,abs_tol=1e-9)
    return settings,differences


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('runs',nargs='+',help='label=results/.../raw')
    a=p.parse_args()
    settings,diffs=[],[]
    for run in a.runs:
        name,path=run.split('=',1)
        point,delta=summarize(Path(path),name)
        settings.extend(point)
        diffs.extend(delta)
    write(a.out/'model.csv',settings)
    write(a.out/'ablation.csv',diffs)
