"""Trace the longest completed batch in each pass back to its start, queue and score bill."""
import csv
from pathlib import Path

import numpy as np

EXP=Path(__file__).resolve().parents[1]

def main():
    rows=[]
    for name in ('replay-001','replay-confirm-001'):
        raw=EXP/'results'/name/'raw'
        with np.load(raw/'timeline.npz') as z:
            for g in (0,65536,131072,262144,524288):
                tag=f'early_{g}'
                for rep in range(2):
                    log=z[tag][32*rep:32*rep+32]
                    meta=z[tag+'_meta'][16*rep:16*rep+16]
                    batches=[]
                    for j,m in enumerate(meta):
                        events=log[log[:,0]==m[0]]
                        assert len(events)==2 and list(events[:,1])==[0,1]
                        batches.append(dict(run=name,rep=rep,grain=g,batch=j+16*rep,
                            response_ms=events[-1,10]-events[0,2],front_from_admit_us=1000*(events[0,3]-events[0,2]),
                            first_issue_from_admission_us=1000*(events[0,5]-events[0,2]),
                            last_return_from_admission_us=1000*(max(events[:,6])-events[0,2]),
                            exposed_score_contention_us=sum(events[:,12])*1000))
                    row=max(batches,key=lambda b:b['response_ms'])
                    assert np.isclose(row['response_ms'],np.percentile(np.repeat(
                        [b['response_ms'] for b in batches],64),99))
                    rows.append(row)
    with (EXP/'analysis/tail_batch.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main()
