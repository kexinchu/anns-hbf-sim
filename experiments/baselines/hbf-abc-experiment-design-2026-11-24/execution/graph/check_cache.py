"""Independent expected answers + actual cache fill/hit/union lifecycle checks."""
import io,json
import numpy as np
from check_cpu import Fixture
from engine import Engine
from assets import Assets
from run import run_window
from hbf_model import Config,HBFModel

def main():
    checked={}
    for org in 'ABC':
        a=Fixture();a.position=np.arange(a.n,dtype=np.uint32);a.code_base=4096;a.adj_base=8192
        a.ranges=Assets.ranges.__get__(a,Fixture)
        fetched=[];original=a.fetch
        def fetch(kind,ids):
            fetched.append((kind,tuple(map(int,ids))));return original(kind,ids)
        a.fetch=fetch
        q=np.array([4.1,11.4,17.7,5.9],np.float32)
        exact=np.argsort(np.sum((a.raw.astype(np.float64)-q)**2,axis=1),kind='stable')[:10]
        e=Engine(a,'cpu',beam=a.n,width=3,rerank=a.n,probes=4,local_steps=4)
        e.enable_payload_cache(org)
        assert all(not np.any(v) for v in e.cache_valid.values())
        models={m:HBFModel(Config(mode=m,trace_limit=10)) for m in ('L3','P3')}
        first,_=run_window(e,np.array([q,q]),org,models,[0,1],io.StringIO(),8*1024**3)
        assert all(np.array_equal(r['ids'],exact) for r in first)
        cut=len(fetched)
        second,metrics=run_window(e,np.array([q,q]),org,models,[2,3],io.StringIO(),8*1024**3)
        assert all(np.array_equal(r['ids'],exact) for r in second)
        assert all(kind=='raw' for kind,ids in fetched[cut:]),fetched[cut:]
        # Same-query pair emits one actual shared raw payload, then real gathers.
        assert len(fetched[cut:])==1,fetched[cut:]
        assert metrics['actual_union_payload_bytes']==a.n*a.d*4
        checked[org]=dict(cold_fill_then_warm_metadata_hit=True,query_pair_raw_union=True,
                         independently_expected_exact_ids=True,second_window_payload_bytes=metrics['actual_union_payload_bytes'])
    print(json.dumps(checked))

if __name__=='__main__':main()
