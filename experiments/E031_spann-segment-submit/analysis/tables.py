"""Build the predeclared paired segment-size comparison from completed run receipts."""
import csv
import json
from pathlib import Path
from statistics import mean,median

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
RESULTS=EXP/'results'
GRAINS=json.loads((EXP/'configs/paired.json').read_text())['grains']
ROUNDS={'main':('gpu-001','replay-001'),'confirm':('confirm-001','replay-confirm-001')}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name,data):
    with (HERE/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,list(data[0]));wr.writeheader();wr.writerows(data)


def main():
    cuda=[]
    grid=[]
    for label,(gpu,sim) in ROUNDS.items():
        samples={(int(r['batch']),int(r['grain']),int(r['trial'])):r
                 for r in rows(RESULTS/gpu/'raw/timing.csv')}
        assert len(samples)==32*len(GRAINS)*7
        for g in GRAINS:
            for rep in ('0','1','both'):
                batches=list(range(32)) if rep=='both' else list(range(int(rep)*16,int(rep)*16+16))
                def paired(key,delta=False):
                    return [median(float(samples[b,g,t][key])-(float(samples[b,0,t][key]) if delta else 0)
                                   for t in range(7)) for b in batches]
                lead=[-a for a in paired('first_us',True)]
                cuda.append(dict(round=label,grain=g,rep=rep,local_first_us=mean(paired('first_us')),
                        first_earlier_us=mean(lead),first_earlier_batches=sum(a>0 for a in lead),
                        prod_us=mean(paired('production_event_us')),extra_prod_us=mean(paired('production_event_us',True)),
                        active_last_us=mean(paired('last_ready_us'))))
        rws=rows(RESULTS/sim/'raw/passes.csv')
        baseline={(r['scenario'],r['rep']):r for r in rws if int(r['grain'])==0}
        for r in rws:
            other=baseline[r['scenario'],r['rep']]
            for k in ('wire_bytes','useful_bytes','pages','scored','recall'):
                assert r[k]==other[k]
            def improvement(key):
                return float(other[key])-float(r[key])
            grid.append(dict(round=label,first_ready_earlier_us=improvement('first_ready_us'),
                             first_issue_earlier_us=improvement('first_issue_us'),
                             hbm_penalty_change_us=-improvement('contention_us'),**r))
    save('cuda_pairs.csv',cuda)
    save('model_grid.csv',grid)
    decisions=[]
    for mode in ('early','held'):
        for grain in GRAINS[1:]:
            match=[r for r in grid if r['scenario']==mode and int(r['grain'])==grain]
            tests=[r for r in match if r['rep'] in ('0','1')]
            both,=[r for r in match if r['rep']=='both' and r['round']=='confirm']
            qp=lambda r:float(r['qps_gain_vs_whole_pct'])
            p99=lambda r:float(r['p99_gain_vs_whole_us'])
            assert len(tests)==4
            decisions.append(dict(visibility=mode,grain=grain,combined_confirm_qps=both['qps'],
                combined_confirm_p99_ms=both['p99_ms'],min_qps_gain_pct=min(map(qp,tests)),
                min_p99_saved_us=min(map(p99,tests)),pass_count=sum(qp(r)>0 and p99(r)>0 and
                int(r['memory_budget_ok']) and float(r['mean_ms'])<=10 for r in tests)))
    save('decision.csv',decisions)
    for mode in ('early','held'):
        ok=[r for r in decisions if r['visibility']==mode and r['pass_count']==4]
        print(mode, max(ok,key=lambda r:float(r['combined_confirm_qps'])) if ok else 'No qualifying grain')


if __name__=='__main__':
    main()
