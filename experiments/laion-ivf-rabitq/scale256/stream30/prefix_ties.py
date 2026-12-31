"""Score every exchanged ID with the original native short kernel and audit native ties."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
from prefix import CompactIndex, PrefixSearch, VP, CALL, FROZEN, WORK, OUT, check

class Audit(PrefixSearch):
    def __init__(self,libpath,index):
        super().__init__(libpath)
        self.index=index
        self.audit_cb=CALL(self.inspect)
        self.a.prefix_scan_all.argtypes=[VP,VP,ct.c_int,ct.c_int,VP,VP]
        self.a.prefix_scan_all.restype=None
    def inspect(self,ctx,ranks,scores,ids):
        try:
            ranked=self.view(ranks,(self.b,480),'i4').get()
            self.lookup={}
            self.unprobed=[]
            for cl in self.clusters:
                # Every query gets the same audit list, with enough rows to keep
                # the search in the exhaustive k>256 path even for a tiny list.
                lst=[cl]
                if self.index.sizes[cl]<=256:
                    pad=int(self.index.sizes.argmax())
                    assert pad!=cl
                    lst.append(pad)
                k=int(self.index.sizes[lst].sum());width=len(lst)
                pairs=np.empty((self.b,width,2),'i4')
                pairs[:,:,0]=lst
                pairs[:,:,1]=np.arange(self.b)[:,None]
                gpairs=cp.asarray(pairs);gs=cp.empty((self.b,k),'f4');gi=cp.empty((self.b,k),'u4')
                self.a.prefix_scan_all(ctx,gpairs.data.ptr,width,k,gs.data.ptr,gi.data.ptr)
                scores_,ids_=gs.get(),gi.get()
                for qi,ask in self.ask.items():
                    target=self.labels[ask]==cl
                    if not target.any(): continue
                    if cl not in ranked[qi]:
                        self.unprobed.extend((int(qi),int(x)) for x in ask[target])
                    order=np.argsort(ids_[qi]);sorted_ids=ids_[qi,order]
                    pos=np.searchsorted(sorted_ids,ask[target]);assert np.array_equal(sorted_ids[pos],ask[target])
                    for x,s in zip(ask[target],scores_[qi,order[pos]]):self.lookup[qi,int(x)]=float(s)
            self.view(scores,(self.b,512),'f4').fill(0)
            self.view(ids,(self.b,512),'u4').fill(0)
            return 0
        except BaseException as exc:
            self.error=exc;return -1
    def call(self,q,hook):
        self.error=None
        self.b=len(q)
        assert self.a.prefix_bind(self.lib._handle,self.audit_cb if hook else None)==0
        gq=cp.asarray(q);gi=cp.empty((self.b,512),'i8');gs=cp.empty_like(gi,'f4')
        t0=perf_counter_ns()
        st=self.lib.ivf_search(self.handle,480,self.b,512,gq.data.ptr,gi.data.ptr,gs.data.ptr)
        if self.error:raise self.error
        check(self.lib,st);h=gi.get();dt=(perf_counter_ns()-t0)/1e6
        return h,gs.get(),dt

def main(batches,compact):
    raw=CompactIndex(WORK/'30m.short.bin')
    ids=raw.arrays[-1].view('u4').ravel()
    labels=np.empty(len(ids),'u2');labels[ids]=np.repeat(np.arange(len(raw.sizes),dtype='u2'),raw.sizes.astype('i8'))
    libpath=Path('build/laion-ivf/ivf-precision-v1/int8-dp4a/native.so') if compact else FROZEN/'serve.so'
    ep=Audit(libpath,raw);ep.labels=labels
    if not compact:ep.open(WORK/'30m.short.bin')
    frozen=np.load(FROZEN/'30m.p480.k512.short.npy')[256:]
    q=np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
    for b in batches:
        traces={}
        for c in (480,240,120,60):
            with np.load(OUT/f'resident/b{b}.c{c}.npz') as t:traces[c]=(t['prefix_ids'][:,-1].reshape(-1,512),t['final_scores'].reshape(-1,512))
        cand={c:[] for c in traces}
        for c,(r,z) in traces.items():
            for i in range(len(r)):
                both=set(r[i])^set(frozen[i])
                if both:cand[c].append((i,np.array(sorted(both),'u4')))
        changed=sorted(set(i for matches in cand.values() for i,_ in matches))
        audit=[];native=[]
        for start in sorted({i//b*b for i in changed}):
            ask={qi:np.unique(np.concatenate([dif for matches in cand.values() for i,dif in matches if i==start+qi]))
                 for qi in range(b) if start+qi in changed}
            ep.ask=ask;ep.clusters=np.unique(np.concatenate([labels[a] for a in ask.values()]))
            if compact:
                import os
                tmp=Path(f"/dev/shm/stream30-audit-{os.getpid()}.bin")
                raw.write(tmp,q[start:start+b],np.r_[ep.clusters,raw.sizes.argmax()]);ep.open(tmp);tmp.unlink()
            ep.call(q[start:start+b],True)
            for c,(h,s) in traces.items():
                for qi in ask:
                    i=start+qi
                    add=np.setdiff1d(h[i],frozen[i]);drop=np.setdiff1d(frozen[i],h[i]);cut=float(s[i,-1])
                    if not len(add):continue
                    av=[ep.lookup[qi,int(x)] for x in add];dv=[ep.lookup[qi,int(x)] for x in drop]
                    outside=[x for qj,x in ep.unprobed if qj==qi and x in drop]
                    audit.append(dict(b=b,c=c,q=i,exchanged=len(add),cutoff=cut,added_min=min(av),added_max=max(av),missing_min=min(dv),missing_max=max(dv),same=(min(av)==max(av)==min(dv)==max(dv)==cut),missing_outside_route=len(outside)))
            for rep in range(5):
                got,_,ms=ep.call(q[start:start+b],False)
                native.append(dict(start=start,rep=rep,mean_ms=ms,overlaps=[len(np.intersect1d(got[qi],frozen[start+qi])) for qi in range(b)]))
            if compact:ep.close()
        path=OUT/f'ties.b{b}.json'
        path.write_text(json.dumps(dict(audit=audit,native=native,trigger=dict(
                duplicate_last={str(c):int((s[:,-1]==s[:,-2]).sum()) for c,(_,s) in traces.items()},
                all_ties=all(x['same'] for x in audit))),indent=2))
        print(path,'affected',changed,'identical cutoff',sum(x['same'] for x in audit),'of',len(audit),flush=True)
    if not compact:ep.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('b',type=int,nargs='+');p.add_argument('--compact',action='store_true');a=p.parse_args();main(a.b,a.compact)
