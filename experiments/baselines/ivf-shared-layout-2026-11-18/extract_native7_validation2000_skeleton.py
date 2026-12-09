"""SOURCE ONLY helpers for future actual geometry7B development extraction.

No runnable extraction CLI: certificate/manifest/CPU32/raw-quality orchestration
is intentionally not yet implemented. Main fails closed. No CuPy import until
an explicitly called session constructor. Old producers remain immutable.
"""
from pathlib import Path
import numpy as np


def exact_partition_topk(scores, k):
    """Exact finite float32 scores; ties by lowest routed position, no fullsort."""
    assert scores.dtype==np.float32 and scores.ndim==1 and len(scores)>=k>0
    assert np.isfinite(scores).all() and np.all(scores>=0)
    partition=scores.copy();partition.partition(k-1);threshold=partition[k-1];del partition
    smaller=[];equal=[];remaining=k
    # Bound tie-index temporaries even if every score is identical.
    for lo in range(0,len(scores),65536):
        row=scores[lo:lo+65536]
        a=np.flatnonzero(row<threshold).astype('i4')+lo
        smaller.append(a);remaining-=len(a)
    assert remaining>=0
    for lo in range(0,len(scores),65536):
        if remaining==0:break
        a=np.flatnonzero(scores[lo:lo+65536]==threshold)[:remaining].astype('i4')+lo
        equal.append(a);remaining-=len(a)
    assert remaining==0
    result=np.concatenate(smaller+equal);assert len(result)==k
    result.sort();return result


def create_session_after_external_gates(codes,books,counts,starts,centers,k,code_hashes):
    """Caller MUST first pass immutable build/audit/certificate and GPU lock gates.

    This helper supplies no authorization and is not wired to a runnable driver.
    """
    expected=[Path('/home/kexin/ivf-shared-layout-2026-11-18/resident7/geometry_codes_v1')/f'codes7_file{d}.bin' for d in (0,1)]
    assert list(map(Path,codes))==expected and k in (20000,30000,50000)
    import cupy as cp
    # OrdinaryServing imports OLD-module kernel objects. Compile these actual
    # objects explicitly BEFORE7GB load/arena, even though clone text is equal.
    import ordinary_serving as ordinary
    ordinary.FULL.compile();ordinary.TILE.compile();cp.cuda.Device().synchronize()
    compiled=dict(free_bytes=int(cp.cuda.runtime.memGetInfo()[0]),pool_bytes=int(cp.get_default_memory_pool().total_bytes()))
    from adaptive_native_producer_7b import ResidentProducer
    p=ResidentProducer(7,expected,books,counts,starts,centers,max_r=k,reserve_bytes=8388608,expected_file_sha=code_hashes)
    s=ordinary.OrdinaryServing(p,k,'custom',0)
    # No s.full_capacity>=p.max_n requirement: actual7B may legitimately tile.
    return p,s,compiled


def diagnostic_extract_one(p,s,cells,query):
    """Run actual producer, then an untimed bounded score replay in dead scratch.

    Returned timings intentionally absent. Host fullscore4N and partition4N are
    diagnostic allocations; no second GPU arena or new offset buffer is used.
    """
    import cupy as cp
    from ordinary_serving import TILE
    assert int(p.counts[cells].sum())>=s.k
    s.run(cells,query);p.stream.synchronize();kind=s.last_kind
    got=s.positions()
    assert got.shape==(s.k,) and len(np.unique(got))==s.k and got.min()>=0 and got.max()<p.n
    # Device output is now copied; its arena backing storage may be overwritten.
    scores=np.empty(p.n,dtype='f4')
    chunk_limit=min(int(s.capacity),int(s.w.candidates.size))
    assert chunk_limit>0
    with p.stream:p.setup()
    for off in range(0,p.n,chunk_limit):
        count=min(chunk_limit,p.n-off)
        with p.stream:
            s.w.offset.fill(off)
            TILE(((count+255)//256,),(256,),
                 (p.dev[0],p.dev[1],p.meta,p.ends,p.table,s.w.candidates,s.w.offset,
                  np.int32(p.n),np.int32(count),np.int32(p.bits),np.int32(p.ks)))
        scores[off:off+count]=cp.asnumpy(s.w.candidates[:count],stream=p.stream)
    reference=exact_partition_topk(scores,s.k)
    assert np.array_equal(got,reference),'actual selected set differs from diagnostic GPU scores'
    return dict(positions=got,scores=scores,actual_plan=kind,n=int(p.n),R=int(s.k),diagnostic_chunk_capacity=chunk_limit)


if __name__=='__main__':
    raise SystemExit('SOURCE SKELETON ONLY: full7B audit/certificate gates and extraction driver are not implemented; no GPU run authorized')
