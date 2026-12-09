from conditional_factors import *
from residual_simulator import replay_query,summarize
from types import MethodType

def admission(policy,wi,candidates,admitted,state):
    # Strictly ex-post: completed selection and finite-window admission cannot use these labels.
    future={int(policy.vp[v]) for w in policy.q['demands'][wi+1:] for v in w}
    useful=set(candidates)&future;new=set(admitted)
    covered=set(state['host'])|set(state['outstanding'])|set(state['required'])
    policy.stats['candidate_page_opportunities']+=len(set(candidates))
    policy.stats['useful_candidate_page_opportunities']+=len(useful)
    policy.stats['useful_new_admissions']+=len(useful&new)
    policy.stats['useful_already_covered']+=len((useful&covered)-new)
    policy.stats['useful_omitted_window']+=len(useful-covered)
    policy.stats['nonfuture_new_admissions']+=len(new-future)

class QueueExtension(FactorPolicy):
    def prepare(self,wi,pages,groups,state):
        raw,cost=super().prepare(wi,pages,groups,state)
        if self.f.get('append_queue8',False):
            assert not self.f.get('page_filter',False) and self.f.get('page_order','original')=='original'
            extra=[int(self.vp[v]) for g in self.q['predictions'][wi][:8] for v in g if not self.pins[self.vp[v]]]
            raw=list(dict.fromkeys(raw+extra))
        return raw,cost

def run_factor(context,factor):
    rows=[];f=factor_spec(factor)
    for qi,q in enumerate(context['queries']):
        work,policy=make_case(context,qi,f)
        if f.get('append_queue8',False):policy=QueueExtension(q,context['vp'],context['pins'],E.query_scores(context['flat'],qi),f)
        policy.on_admission=MethodType(admission,policy)
        row=replay_query(work,context['vp'],context['banks'],context['config'],policy=policy,budget=context['budget'])
        row.update(policy.stats);row['query_id']=q['query_id'];row['ready_labels']=policy.ready_labels
        rows.append(row)
    summary=summarize([{k:v for k,v in row.items() if k!='ready_labels'} for row in rows])
    return dict(factor=f,layout=context['layout'],ledger=context['ledger'],cache_plan=context['plan'],budget=context['budget'],summary=summary,rows=rows)
