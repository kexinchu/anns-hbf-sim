"""Remote compact report for completed fixed512 counterfactuals; no labels."""
import hashlib,json,socket,statistics
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/two_query_bank_test512_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
path=D/'complete.json';before=sha(path);r=json.loads(path.read_text())
assert r['complete'] and r['phase']=='test' and r['pairs']==512
rows=r['rows'];qids=list(dict.fromkeys(x['qid'] for x in rows));actions=list(dict.fromkeys(x['action'] for x in rows))
assert len(qids)==512 and len(actions)==7 and len(rows)==512*7*2
by={(x['qid'],x['action'],x['schedule']):x for x in rows};assert len(by)==len(rows)
summary={};deltas={}
for action in actions:
    idle=[by[q,action,'idle'] for q in qids];burst=[by[q,action,'two_query_burst'] for q in qids]
    delta=[b['target_from_own_gpu_start_us']-a['target_from_own_gpu_start_us'] for a,b in zip(idle,burst)]
    deltas[action]=delta
    summary[action]=dict(mean_producer_us=statistics.mean(x['target_P_us'] for x in idle),
        mean_idle_own_start_us=statistics.mean(x['target_from_own_gpu_start_us'] for x in idle),
        mean_burst_own_start_us=statistics.mean(x['target_from_own_gpu_start_us'] for x in burst),
        mean_idle_application_latency_us=statistics.mean(x['target_application_latency_us'] for x in idle),
        mean_burst_application_latency_us=statistics.mean(x['target_application_latency_us'] for x in burst),
        mean_state_penalty_us=statistics.mean(delta),max_state_penalty_us=max(delta),
        contention_pairs=sum(x['raw_ready_state']['queued_unique_pages']+x['raw_ready_state']['admitted_pages']>0 for x in burst),
        changed_cost_pairs=sum(abs(x)>1e-6 for x in delta),
        mean_background_delay_us=statistics.mean(x['background_delay_vs_alone_us'] for x in burst),
        max_background_delay_us=max(x['background_delay_vs_alone_us'] for x in burst),
        R_counts={str(k):sum(x['R']==k for x in burst) for k in (20000,50000,100000)})
fixed=[f'fixed_{k}' for k in (20000,50000,100000)]
def ranges(arms):return [max(deltas[a][i] for a in arms)-min(deltas[a][i] for a in arms) for i in range(512)]
reversals=[]
for q in qids:
    for a,b in ((fixed[0],fixed[1]),(fixed[1],fixed[2]),(fixed[0],fixed[2])):
        di=by[q,a,'idle']['target_from_own_gpu_start_us']-by[q,b,'idle']['target_from_own_gpu_start_us']
        db=by[q,a,'two_query_burst']['target_from_own_gpu_start_us']-by[q,b,'two_query_burst']['target_from_own_gpu_start_us']
        if abs(di)>1e-6 and abs(db)>1e-6 and di*db<0:
            reversals.append(dict(qid=q,arms=[a,b],idle_a_minus_b_us=di,burst_a_minus_b_us=db,
                rows=[by[q,x,s] for x in (a,b) for s in ('idle','two_query_burst')]))
out=dict(complete=True,pairs=512,actions=summary,elapsed_s=r['elapsed_s'],
    mean_fixed_action_state_shift_range_us=statistics.mean(ranges(fixed)),
    max_fixed_action_state_shift_range_us=max(ranges(fixed)),
    mean_all_action_state_shift_range_us=statistics.mean(ranges(actions)),
    fixed_pairwise_cost_order_reversals=len(reversals),reversal_witnesses=reversals,
    input_complete_sha256=before,freeze_sha256=r['freeze_sha256'],summary_source_sha256=sha(__file__),
    scope='Cost-only model analysis, no quality labels. Order flips are measured-producer plus fixedFIFO model phenomena, not intrinsic nested-work or quality-feasible dominance reversals. Two-query synthetic burst, not natural arrivals or E2E.')
assert sha(path)==before
(D/'compact.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='reversal_witnesses'},indent=2))
