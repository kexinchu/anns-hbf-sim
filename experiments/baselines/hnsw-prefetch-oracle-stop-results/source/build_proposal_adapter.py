from pathlib import Path
s=Path('oracle_adapter.py').read_text()
s=s.replace('import socket,sys,json,time,hashlib','import socket,sys,json,time,hashlib,bisect')
s=s.replace('assert oracle_mode in ("causal","owner_filter","future","no_hbf")','assert oracle_mode in ("causal","owner_filter","future","no_hbf","proposal")\n    if oracle_mode=="proposal":assert instant_prediction and zero_prediction_cost')
s=s.replace("s=dict(spec);s['combine_cached']=False","s=dict(spec);s['combine_cached']=False\n    if oracle_mode=='proposal':assert not s.get('idle',False),'merged proposal oracle requires idle=False'")
s=s.replace("        if oracle_mode=='owner_filter':obj=OwnerFutureFilter(obj,last_uses[qi])","        if oracle_mode=='proposal':obj=ProposalTimingPolicy(obj,catalogs[qi],lookahead)\n        elif oracle_mode=='owner_filter':obj=OwnerFutureFilter(obj,last_uses[qi])")
s=s.replace("return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,","return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,\n        proposal_timing_stats={k:sum(getattr(x,'proposal_stats',{}).get(k,0) for x in policies) for k in ['waves','raw_pre','raw_post','raw_union','never_removed','beyond_horizon_removed','selected']},")
s=s.replace("target_scope='owner_filter removes","proposal_scope='proposal mode only: form current-state base PQ preissue union prepare at wave entry; require idle=False; remove owner-never-future and beyond horizon pages; stable earliest-next-use ordering; issue once; selected subset checked every wave; no new page identity; cross-wave cache/readygate feedback retained',\n          target_scope='owner_filter removes")
s+='''
class ProposalTimingPolicy:
    """Keep only current PQ proposals; clairvoyantly filter and order their use times."""
    approx_scored_vectors=0
    prep_charged_us=0.
    exact_scored_this_wave=0
    def __init__(self,base,catalog,horizon):
        self.base=base;self.catalog=catalog;self.horizon=horizon;self.positions={};self.proposal_stats={}
        for wi,wave in enumerate(catalog):
            for page in wave:self.positions.setdefault(page,[]).append(wi)
    def __getattr__(self,name):return getattr(self.base,name)
    def add(self,key,n):self.proposal_stats[key]=self.proposal_stats.get(key,0)+n
    def preissue(self,wi,state):
        # With idle=False the base target selection only inspects unchanged host
        # state; moving prepare before physical preissue adds no target information.
        pre=list(self.base.preissue(wi,state))
        post,_=self.base.prepare(wi,self.catalog[wi],[],state)
        post=list(post);raw=list(dict.fromkeys(pre+post));ranked=[];never=0;beyond=0
        for rank,page in enumerate(raw):
            positions=self.positions.get(page,[]);i=bisect.bisect_right(positions,wi)
            if i==len(positions):never+=1;continue
            nxt=positions[i]
            if nxt-wi>self.horizon:beyond+=1;continue
            ranked.append((nxt,rank,page))
        ranked.sort()
        selected=[page for _,_,page in ranked]
        assert set(selected)<=set(raw),'oracle added a non-PQ target'
        assert len(selected)==len(set(selected))
        assert len(selected)+never+beyond==len(raw)
        self.add('waves',1);self.add('raw_pre',len(pre));self.add('raw_post',len(post))
        self.add('raw_union',len(raw));self.add('never_removed',never)
        self.add('beyond_horizon_removed',beyond);self.add('selected',len(selected))
        return selected
    def prepare(self,*args):return [],0.
'''
Path('proposal_adapter.py').write_text(s)
