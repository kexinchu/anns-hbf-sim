from pathlib import Path
s=Path('oracle_adapter.py').read_text()
s=s.replace("    policies=[]","    policies=[];coverage_rows=[]")
s=s.replace("        policies.append(obj)","        obj=CoveragePolicy(obj,catalogs[qi],last_uses[qi],prefixes[qi],rid,queries[qi]['query_id'],coverage_rows)\n        policies.append(obj)")
s=s.replace("return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,","return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,\n        logical_proposal_coverage=coverage_rows,coverage_scope='union of preissue and prepare logical targets before physical window admission; cold removes wave-entry host/inflight after current mandatory demand enqueue but before any prefetch; not physical-arrival hits',")
s=s.replace("        out=[p for p in pages if self.last_uses.get(p,-1)>wi]","        self.coverage_last_input=list(pages)\n        out=[p for p in pages if self.last_uses.get(p,-1)>wi]")
s+='''
class CoveragePolicy:
    def __init__(self,base,catalog,last_uses,start_wave,rid,qid,records):
        self.base=base;self.catalog=catalog;self.last_uses=last_uses;self.start_wave=start_wave
        self.rid=rid;self.qid=qid;self.records=records
    def __getattr__(self,name):return getattr(self.base,name)
    def preissue(self,wi,state):
        self.present=set(state['host'])|set(state['outstanding'])
        self.pre=list(self.base.preissue(wi,state))
        self.pre_raw=list(getattr(self.base,'coverage_last_input',self.pre))
        return self.pre
    def prepare(self,wi,pages,groups,state):
        post,cost=self.base.prepare(wi,pages,groups,state)
        post_raw=list(getattr(self.base,'coverage_last_input',post))
        if wi>=self.start_wave:
            proposed=set(self.pre)|set(post);raw=set(self.pre_raw)|set(post_raw)
            row=dict(request_id=self.rid,query_id=self.qid,wave=wi,pre_count=len(self.pre),post_count=len(post),
                     union_proposals=len(proposed),raw_union_proposals=len(raw),
                     would_filter_unique=sum(self.last_uses.get(p,-1)<=wi for p in raw),
                     removed_unique=len(raw-proposed),
                     removed_phase_count=(len(self.pre_raw)-len(self.pre))+(len(post_raw)-len(post)))
            for name,start,end in [('next1',wi+1,wi+2),('next2_only',wi+2,wi+3),('next12',wi+1,wi+3)]:
                truth=set(p for w in self.catalog[start:end] for p in w)
                cold=truth-self.present
                row[name]=dict(target_pages=len(truth),covered_pages=len(truth&proposed),
                               cold_target_pages=len(cold),cold_covered_pages=len(cold&proposed),
                               whole_covered=bool(truth and truth<=proposed),
                               cold_whole_covered=bool(cold and cold<=proposed))
            self.records.append(row)
        return post,cost
'''
Path('coverage_adapter.py').write_text(s)
