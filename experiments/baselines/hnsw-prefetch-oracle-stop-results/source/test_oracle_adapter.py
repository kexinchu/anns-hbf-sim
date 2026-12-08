import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import sys,json,time,multiprocessing as mp
from pathlib import Path
R=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(R/'multiquery'))
import shared_adapter as old
import oracle_adapter as new
class Base:
    prep_charged_us=0.;approx_scored_vectors=0;exact_scored_this_wave=0
    def preissue(self,*args):return [10,20,30]
    def prepare(self,*args):return [30,20,10],7.
f=new.OwnerFutureFilter(Base(),{10:0,20:2,30:1})
assert f.preissue(1,{})==[20]
assert f.prepare(1,[],[],{})==([20],7.)
assert f.removed==4
p=new.FuturePolicy([[1],[2,3],[3,4],[5]],2,1)
assert p.preissue(0,{})==[]
assert p.preissue(1,{})==[3,4,5]
assert p.preissue(3,{})==[]
assert new.FuturePolicy([[],[],[],[10],[20],[30]],2,0,future_floor=3).preissue(0,{})==[10,20]
assert new.FuturePolicy([[1],[2]],1,0,False).preissue(0,{})==[]
base=json.loads((R/'multiquery/load_tuning/frozen_selection_refined.json').read_text())
rec=next(r for r in base['selection'] if r['cell']['layout']=='gorder' and r['cell']['gpu_mode']=='dispatch_microbatch_max32' and r['cell']['rate']==16000)
args=dict(split='validation',layout='gorder',spec=rec['candidate']['spec'],gpu_mode='dispatch_microbatch_max32',rate=16000,seed=20261117,limit=32,warmup_cycles=1,measure_cycles=1)
def one(variant):
    kw=dict(args,**variant)
    r=new.run_case(**kw)
    return variant,r
if __name__=='__main__':
    variants=[dict(oracle_mode='causal',reclaim_codes=False)]
    variants += [dict(oracle_mode=mode,reclaim_codes=reclaim,instant_prediction=True) for mode in ['causal','owner_filter'] for reclaim in [False,True]]
    variants += [dict(oracle_mode='future',reclaim_codes=True,lookahead=h) for h in [1,2,4,8]]
    variants += [dict(oracle_mode='future',reclaim_codes=True,lookahead=2,oracle_start='admission')]
    variants += [dict(oracle_mode='no_hbf',reclaim_codes=True)]
    with mp.get_context('fork').Pool(4) as pool:results=list(pool.imap(one,variants))
    prior=old.run_case(**args,gpu_profile_path=R/'multiquery/free_score_diagnostic/free_gpu_profile.json',policy_profile_path=R/'multiquery/free_score_diagnostic/free_policy_profile.json')
    first=results[0][1]
    assert first['result']==prior['result'],'new causal adapter changed event trajectory'
    budget=first['ledger']['incremental_plus_common_search_control_bytes']
    exact_count=first['result']['gpu_kind_tasks']['exact']
    for variant,r in results:
        assert r['ledger']['incremental_plus_common_search_control_bytes']==budget
        assert r['result']['gpu_kind_tasks']['exact']==exact_count
        assert r['result']['gpu_kind_busy_us'].get('score',0)==0
        assert r['result']['gpu_kind_busy_us'].get('prep',0)==0
        if variant.get('instant_prediction') or variant['oracle_mode'] in ['future','no_hbf']:
            assert r['result']['gpu_kind_tasks'].get('score',0)==0
            assert r['result']['gpu_kind_tasks'].get('prep',0)==0
        if variant['reclaim_codes']:
            assert r['ledger']['incremental']['code_bytes']==0
            assert r['cache_plan']['total_cache_pages']==3958
        if variant['oracle_mode']=='no_hbf':
            assert r['result']['global'].get('senses',0)==0
        print(variant,round(r['metrics']['p99_response_us'],3),r['result']['global'].get('senses',0),flush=True)
    Path('smoke_audit.json').write_text(json.dumps({'unit_checks':'owner-filter/order/start/disable PASS','legacy_free_score_full_result_exact_parity':True,'budget_equality':budget,'exact_task_count_all_variants':exact_count,'results':[dict(variant=v,metrics=r['metrics'],ledger=r['ledger'],cache_plan=r['cache_plan'],source_sha256=r['source_sha256']) for v,r in results]},indent=2))
    print('PASS 11 remote smoke variants; exact free-score parity; budget, zero-score, mandatory exact task invariants',flush=True)
