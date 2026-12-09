from pathlib import Path
R=Path(__file__).resolve().parent.parent
s=(R/'multiquery/shared_adapter.py').read_text()
s=s.replace('D=Path(__file__).resolve().parent;R=D.parent',"D=Path(__file__).resolve().parents[1]/'multiquery';R=D.parent\nsys.path.insert(0,str(D))")
s=s.replace('bootstrap_reps=0,include_upper=True):','bootstrap_reps=0,include_upper=True,oracle_mode="causal",reclaim_codes=False,zero_prediction_cost=True,lookahead=2,oracle_start="l0_only"):\n    assert oracle_mode in ("causal","owner_filter","future","no_hbf")\n    assert lookahead in (1,2,4,8,16,32,64,128)\n    assert oracle_start in ("l0_only","admission")')
s=s.replace("shared_ledger(s['method'],s.get('pool_mib',16),max_active,global_spec_window)","shared_ledger('ordinary' if reclaim_codes else s['method'],s.get('pool_mib',16),max_active,global_spec_window)")
s=s.replace("pp=Path(policy_profile_path or R/'gpu_candidate_no_gate_profile.json')","pp=Path(policy_profile_path or (D/'free_score_diagnostic/free_policy_profile.json' if zero_prediction_cost else R/'gpu_candidate_no_gate_profile.json'))")
s=s.replace("gp=Path(gpu_profile_path or D/'shared_gpu_final_profile.json')","gp=Path(gpu_profile_path or (D/'free_score_diagnostic/free_gpu_profile.json' if zero_prediction_cost else D/'shared_gpu_final_profile.json'))")
s=s.replace('upper_stages=0','upper_stages=0;prefixes=[0]*len(queries)')
s=s.replace("counts=list(u['distance_counts']);n=len(counts);q=dict(source)","counts=list(u['distance_counts']);n=len(counts);prefixes[i]=n;q=dict(source)")
old="""    def factory(q,qi,rid):
        obj=E.CausalPolicy(queries[qi],vp,pins,s,p,None if scores is None else scores[qi]);obj.page_bank=banks
        return obj"""
new="""    catalogs=[[list(dict.fromkeys(int(vp[v]) for v in wave if not pins[vp[v]])) for wave in q['demands']] for q in queries]
    last_uses=[{page:wi for wi,wave in enumerate(cat) for page in wave} for cat in catalogs]
    policies=[]
    if oracle_mode=='no_hbf':
        for q in work:q['demands']=[[] for _ in q['demands']]
    def factory(q,qi,rid):
        obj=E.CausalPolicy(queries[qi],vp,pins,s,p,None if scores is None else scores[qi]);obj.page_bank=banks
        if oracle_mode=='owner_filter':obj=OwnerFutureFilter(obj,last_uses[qi])
        elif oracle_mode in ('future','no_hbf'):
            obj=FuturePolicy(catalogs[qi],lookahead,(prefixes[qi] if oracle_start=='l0_only' else 0),enabled=oracle_mode=='future')
        policies.append(obj)
        return obj"""
assert old in s;s=s.replace(old,new)
s=s.replace("return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,","return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,\n        oracle_metadata=dict(mode=oracle_mode,reclaim_codes=reclaim_codes,zero_prediction_cost=zero_prediction_cost,lookahead=lookahead,oracle_start=oracle_start,\n          removed_owner_futureless_candidates=sum(getattr(x,'removed',0) for x in policies),\n          filter_scope='owner future demands only; may exclude cross-query useful opportunities; not perfect global-use filtering',\n          memory_scope='ordinary ledger deletes code/assets/PQscratch, oracle provides zero-storage prediction information' if reclaim_codes else 'PQ code/assets/scratch retained when spec method is pq8t',\n          bound_status='same-scheduler relaxed replay; no-HBF model relaxes physical capacity and no greedy replay is a certified optimum'),")
s=s[:s.index("\nif __name__=='__main__':")]
classes='''

class OwnerFutureFilter:
    """Only delete proposed pages whose owner has no strictly later demand."""
    def __init__(self,base,last_uses):self.base=base;self.last_uses=last_uses;self.removed=0
    def __getattr__(self,name):return getattr(self.base,name)
    def filter(self,pages,wi):
        out=[p for p in pages if self.last_uses.get(p,-1)>wi]
        self.removed+=len(pages)-len(out);return out
    def preissue(self,wi,state):return self.filter(self.base.preissue(wi,state),wi)
    def prepare(self,wi,pages,groups,state):
        targets,cost=self.base.prepare(wi,pages,groups,state)
        return self.filter(targets,wi),cost

class FuturePolicy:
    """Future exact demand pages ordered by earliest use; physical limits unchanged."""
    def __init__(self,catalog,lookahead,start_wave,enabled=True):
        self.catalog=catalog;self.lookahead=lookahead;self.start_wave=start_wave;self.enabled=enabled
    def preissue(self,wi,state):
        if not self.enabled or wi<self.start_wave:return []
        return list(dict.fromkeys(p for wave in self.catalog[wi+1:wi+1+self.lookahead] for p in wave))
    def prepare(self,*args):return [],0.
'''
s+=classes
(R/'oracle_stop/oracle_adapter.py').write_text(s)
