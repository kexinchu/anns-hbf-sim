"""Remote-only, isolated sensitivity study of an existing causal trace engine.

All counterfactual resource changes are diagnostics, not new system speedups.
Original sources, traces, measured GPU profiles and frozen policies stay read-only.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys, json, hashlib, socket, time, argparse, multiprocessing as mp
from pathlib import Path
import numpy as np

assert socket.gethostname().startswith('cloudsys')
R=Path('/home/kec23008/hbf-pq-prefetch-remote/hnsw-cheap-prefetch')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'multiquery'))
import shared_adapter as A
import shared_simulator as S

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,indent=2));t.replace(p)

def run(job):
    name,seed,smoke=job
    base_candidate=S.Engine.bank_candidate
    base_run=S.Engine.run
    extra={}
    def strict(self,b):
        hit=self.heap_top(self.hitq[b]);miss=self.heap_top(self.missq[b]);available=[]
        if hit:available.append(hit)
        active=any(p in self.inflight and self.inflight[p]['state'] in ('sensing','ready','transfer')
                   for p in self.buffers[b])
        if miss and not active and self.sensing[b] is None:
            if len(self.buffers[b])<self.c.slots or self.buffers[b][0] not in self.inflight:
                available.append(miss)
        return min(available,key=lambda r:(*self.demand_key(r),not r['hit'],r['seq'])) if available else None
    def measured_run(self):
        result=base_run(self)
        # Count skew is whole-run; utilization and window counts use measurement interval.
        a=np.zeros(self.c.banks); n=np.zeros(self.c.banks,dtype=np.int64)
        nw=np.zeros(self.c.banks,dtype=np.int64)
        w=np.zeros(self.c.banks); prev={}; violations=0
        senses=sorted((r for r in self.ops if r['sense']),key=lambda r:r['sense_start_us'])
        for r in senses:
            b=r['bank'];a[b]+=self.c.sense_us;n[b]+=1
            nw[b]+=int(self.in_window(r['sense_start_us']))
            w[b]+=self.window_overlap(r['sense_start_us'],self.c.sense_us)
            if b in prev and r['sense_start_us']+1e-8<prev[b]:violations+=1
            prev[b]=r['done']
        duration=self.c.measurement_end_us-self.c.measurement_start_us
        # Also verify no new sense starts inside any same-bank transfer, including hits.
        events=[]
        for r in self.ops:
            if 'transfer_start_us' in r:
                events.extend([(r['transfer_start_us'],1,r['bank']), (r['done'],0,r['bank'])])
            if r['sense']:events.append((r['sense_start_us'],2,r['bank']))
        active_transfers=np.zeros(self.c.banks,dtype=np.int64);transfer_violations=0
        for _,kind,b in sorted(events):
            if kind==0:active_transfers[b]-=1
            elif kind==1:active_transfers[b]+=1
            else:transfer_violations+=int(active_transfers[b]>0)
        extra.update(bank_sense_counts=n.tolist(),window_bank_sense_counts=nw.tolist(),bank_busy_fraction=(w/duration).tolist(),
                     max_bank_busy_fraction=float(w.max()/duration),
                     mean_bank_busy_fraction=float(w.mean()/duration),
                     max_to_mean_sense_count=float(n.max()/n.mean()),
                     same_bank_sense_before_previous_transfer_done=violations,
                     same_bank_sense_during_any_transfer=transfer_violations,
                     all_run_senses=int(n.sum()),events=self.event_count)
        if name=='strict':assert violations==0 and transfer_violations==0
        return result
    S.Engine.run=measured_run
    if name=='strict':S.Engine.bank_candidate=strict
    try:
        frozen=R/'multiquery/load_tuning/frozen_selection_refined.json'
        f=json.loads(frozen.read_text())
        target=dict(layout='gorder',gpu_mode='dispatch_microbatch_max32',rate=24000)
        matches=[x for x in f['selection'] if all(x['cell'].get(k)==v for k,v in target.items())]
        assert len(matches)==1, 'frozen policy selector must match exactly one cell'
        rec=matches[0]
        spec=dict(rec['ordinary']['spec'])
        overrides={'record_timeline':False}
        gp=None
        if name=='sense_quarter':overrides['sense_us']=2.72/4
        if name=='sense4':overrides['sense_us']=2.72*4
        if name=='link4':overrides['channel_bytes_per_us']=24000*4
        if name=='slots8':overrides['slots']=8
        if name=='cache32m':spec['pool_mib']=32
        if name=='credits8':overrides['credits']=8
        if name=='gpu_half':
            p=json.loads((R/'multiquery/shared_gpu_final_profile.json').read_text())
            for service in p['services'].values():
                table=service['duration_us_by_batch']
                assert table and all(float(v)>0 for v in table.values())
                for k,v in list(table.items()):table[k]=float(v)*.5
            gp=str(OUT/f'gpu_half_{seed}.json');save(gp,p)
        result=A.run_case('validation' if smoke else 'confirmation527','gorder',spec,
            'dispatch_microbatch_max32',24000,seed,limit=32 if smoke else None,
            warmup_cycles=1,measure_cycles=1 if smoke else 2,
            config_overrides=overrides,gpu_profile_path=gp,bootstrap_reps=0)
        result['sensitivity']=dict(name=name,diagnostic=True,extra=extra,
            scope='fixed frozen policy sensitivity, no retuning, not additive attribution or optimal bound',
            resource_change=name in ('sense_quarter','sense4','link4','slots8','cache32m','gpu_half'))
        result['result'].pop('timeline',None)
        path=OUT/('smoke' if smoke else 'runs')/f'{name}_{seed}.json'
        path.parent.mkdir(exist_ok=True);save(path,result)
        m=result['metrics'];g=result['result']['global']
        return dict(name=name,seed=seed,smoke=smoke,metrics=m,extra=extra,
                    global_stats=g,gpu_kind_busy_us=result['result']['gpu_kind_busy_us'],
                    gpu_batch_histogram=result['result']['gpu_batch_histogram'],
                    ledger=result['ledger'],config=result['result']['config'],
                    wall_seconds=result['wall_seconds'],path=str(path),sha256=sha(path))
    finally:
        S.Engine.run=base_run;S.Engine.bank_candidate=base_candidate

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    names=['baseline','strict','gpu_half'] if args.smoke else ['baseline','strict','sense_quarter','sense4','link4','gpu_half','slots8','cache32m','credits8']
    seeds=[20261117] if args.smoke else [20261119,20261120]
    paths=[Path(__file__),R/'concurrent_analysis/shared_simulator.py',R/'multiquery/shared_adapter.py',
           R/'multiquery/shared_gpu_final_profile.json',R/'multiquery/load_tuning/frozen_selection_refined.json',
           R/'confirmation527_causal.json.gz']
    freeze={str(p):sha(p) for p in paths}
    save(OUT/('smoke_protocol.json' if args.smoke else 'protocol.json'),dict(
        names=names,seeds=seeds,source_hashes=freeze,host=socket.gethostname(),
        no_test_tuning=True,resource_scope='legacy 256-bank/16-channel hypothetical model; no physical HBF calibration',
        gpu_scope='measured primitive curve, graph/control idealized, not native end-to-end GPU ANN'))
    rows=[]
    with mp.get_context('fork').Pool(2 if args.smoke else 4,maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(run,[(n,s,args.smoke) for n in names for s in seeds]):
            rows.append(row);save(OUT/('smoke_summary.json' if args.smoke else 'replay_summary.json'),rows)
            print(row['name'],row['seed'],round(row['metrics']['completed_qps'],1),round(row['metrics']['p99_response_us'],2),round(row['wall_seconds'],2),flush=True)
    assert len(rows)==len(names)*len(seeds),'missing replay rows'
    assert all(sha(p)==v for p,v in freeze.items()),'source/input changed during study'
    print('COMPLETE',len(rows),flush=True)
