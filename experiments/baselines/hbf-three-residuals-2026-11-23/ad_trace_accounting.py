#!/usr/bin/env python3
"""Frozen real GPU-native candidates; CPU-only full-page drainage validation.

No device simulator, no new native search, and no HBF timing/sense measurement.
Captured requested bytes populate sparse page fixtures; unknown other page
bytes are zero. This validates address coverage and retained result semantics.
"""
import argparse, ctypes as C, hashlib, json, socket
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['trace','data','library','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    assert socket.gethostname()!='MacBook-Pro.local', 'Use remote CPU'
    if a.output.exists():raise FileExistsError(a.output)
    result=json.loads((a.trace/'results.json').read_text())
    manifest=json.loads((a.data/'manifest.json').read_text())
    assert result['complete'] and manifest['complete']
    assert sha(a.trace/'results.json')=='633cba4cf71df4116c305d4008cfbcfcfeaaccf8cf7b904a569d50a48ca89438'
    expected={'vectors.npy':'e066ad2dacd0026e11fb306abe4098d0e64dfa0895e2dab39e0c1ac1379999fa',
      'ids.npy':'6fc8cef315392b3ec704ae5100bb09f9e2576a50ad82347c629767b3b44045ed',
      'queries.npy':'2b4a80edd81b9463156dee9aeab81b2ed4b10829ddb299ee7c5c66e63e5e1e79',
      'qids.npy':'a7e0ad27d38094f2cb80251fbb76e1eccf213bbabfdaeb7f612a7b7a58e76f4b',
      'reference_keys.npy':'3988dcfbb2802b854159a6e382a1c36ffbef3d1a2a97c72037a4bcc35e0efdbd'}
    for name,h in expected.items():assert sha(a.data/name)==h,name
    v,ids,q,qids,ref=[np.load(a.data/name,mmap_mode='r',allow_pickle=False) for name in expected]
    assert v.shape==(1024,20000,128) and ids.shape==(1024,20000)
    lib=C.CDLL(str(a.library.resolve()))
    lib.drain.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32,C.c_void_p,C.c_void_p]
    lib.drain.restype=C.c_int
    lib.drain_sectors.argtypes=lib.drain.argtypes
    lib.drain_sectors.restype=C.c_int
    rows=sorted(result['rows'],key=lambda x:x['rid'])
    assert len(rows)==1024 and [r['rid'] for r in rows]==list(range(1024))
    outputs=[]
    for r in rows:
        rid=r['rid']; n=20000
        p=a.trace/f'request_{rid}_demands.npz'
        with np.load(p,allow_pickle=False) as z:
            pages=z['page_keys']; pi=z['page_indices']; within=z['within']; positions=z['positions']
            assert int(z['qid'])==r['qid']==int(qids[rid]) and int(z['rid'])==rid
            assert hashlib.sha256(pages.tobytes()).hexdigest()==r['page_key_sha256']
            assert hashlib.sha256(positions.tobytes()).hexdigest()==r['candidate_position_sha256']
            assert len(pi)==len(within)==len(positions)==n==r['candidate_count']
            assert pages.dtype==np.dtype('uint64') and np.all(pages[1:]>pages[:-1])
            assert np.all((pi>=0)&(pi<len(pages))) and np.all((within>=0)&(within<4096))
            assert np.all(pages//np.uint64(1<<38)<2)
            starts=np.ascontiguousarray(pages[pi]*np.uint64(4096)+within.astype('u8'))
            assert np.all(starts//np.uint64(1<<50)==(starts+131)//np.uint64(1<<50))
        assert np.array_equal(np.unique(np.r_[starts//4096,(starts+131)//4096]),pages)
        ordered=np.sort(starts);assert np.all(ordered[1:]-ordered[:-1]>=132)
        assert np.all(starts%4==0)
        s=starts//64;e=(starts+131)//64
        sectors=np.unique(np.concatenate([(s+i)[s+i<=e] for i in range(4)]))
        raw=np.empty((n,132),dtype='u1');raw[:,:4]=ids[rid].copy().view('u1').reshape(n,4);raw[:,4:]=v[rid]
        out=np.full_like(raw,0xA5);stats=np.zeros(6,dtype='u8')
        assert lib.drain(starts.ctypes.data,raw.ctypes.data,n,out.ctypes.data,stats.ctypes.data)==0
        assert np.array_equal(out,raw) and stats[0]==stats[5]==len(pages) and stats[1]==n*132
        sectorout=np.full_like(raw,0xA5);sectorstats=np.zeros(6,dtype='u8')
        assert lib.drain_sectors(starts.ctypes.data,raw.ctypes.data,n,sectorout.ctypes.data,sectorstats.ctypes.data)==0
        assert np.array_equal(out,sectorout) and sectorstats[0]==len(sectors) and sectorstats[5]==len(pages)
        assert sectorstats[1]==n*132
        outids=out[:,:4].copy().reshape(-1).view('<u4')
        delta=out[:,4:].astype('i4')-q[rid].astype('i4')
        distance=np.sum(delta*delta,axis=1,dtype='u8')
        packed=(distance<<np.uint64(32))|outids.astype('u8')
        top=np.sort(np.partition(packed,9)[:10]);assert np.array_equal(top,ref[rid])
        assert (top&np.uint64(0xffffffff)).tolist()==r['output_ids']
        assert (top>>np.uint64(32)).tolist()==r['output_distances']
        # Both contenders have 192R bytes for payload/workspace. Original common
        # descriptor arrays, producer, GPU scoring, and allocator overhead are
        # outside this incremental ledger and must be charged equally.
        budget=192*n
        workspace=n*132+int(stats[2])+int(stats[3])+65536+int(starts.nbytes)
        assert workspace<=budget
        assert len(sectors)*64<=budget
        sectorworkspace=n*132+int(sectorstats[2])+int(sectorstats[3])+65536+int(starts.nbytes)
        assert sectorworkspace<=budget
        outputs.append(dict(rid=rid,qid=r['qid'],trace_sha256=sha(p),pages=len(pages),
          sectors=len(sectors),sector_bytes=len(sectors)*64,page_bytes=len(pages)*4096,
          compact_bytes=n*132,drain_page_visits=int(stats[0]),repeat_page_visits=int(stats[0])-len(pages),
          fullpage_retain_all_bytes=len(pages)*4096,shared_incremental_budget=budget,
          compact_drain_workspace_bound=workspace,fragment_reserved_bytes=int(stats[2]),
          staging_bytes=int(stats[3]),control_stack_reserve=65536,start_address_bytes=int(starts.nbytes),
          selective_workspace_bound=sectorworkspace,selective_page_visits=int(sectorstats[5]),
          selective_sector_visits=int(sectorstats[0]),selective_byte_identity=True,
          byte_identity=True,exact_top10_identity=True,actual_original_io_bytes=r['io_stats']['read_bytes']))
        if (rid+1)%128==0:print(json.dumps({'validated':rid+1}),flush=True)
    fields=['pages','sectors','sector_bytes','page_bytes','compact_bytes','drain_page_visits','repeat_page_visits','actual_original_io_bytes']
    totals={k:sum(r[k] for r in outputs) for k in fields}
    doc=dict(complete=True,host=socket.gethostname(),queries=len(outputs),script_sha256=sha(__file__),
      library_sha256=sha(a.library),source_sha256=sha(Path(__file__).with_name('ad_page_drain.cpp')),
      input_hashes=expected,results_sha256=sha(a.trace/'results.json'),
      trace_manifest_sha256=sha(a.trace/'manifest.json'),data_manifest_sha256=sha(a.data/'manifest.json'),
      totals=totals,per_query=outputs,shared_incremental_budget_bytes=192*20000,
      maximum_compact_drain_workspace_bound=max(r['compact_drain_workspace_bound'] for r in outputs),
      maximum_selective_workspace_bound=max(r['selective_workspace_bound'] for r in outputs),
      fullpage_over_sector_bytes=totals['page_bytes']/totals['sector_bytes'],
      fullpage_over_useful_bytes=totals['page_bytes']/totals['compact_bytes'],
      measured_senses=False,device_model_executed=False,performance_comparison=False,
      scope=['Frozen real GPU-native final-R descriptors and matching O_DIRECT-exported candidate payloads.',
       'All final demands known before raw I/O. Sequential page union plus complete page staging and compaction needs each logical page once.',
       'Unused bytes are zero placeholders. CPU executor checks captured requested bytes and exact top10, not physical full-page reads.',
       '192R is a declared shared incremental payload/workspace budget, not newly measured peak RSS or physical SRAM. Compact output, extra start-address array, fragment sort allocation, staging and 64KiB control reserve are charged. Common original descriptors/producer/scorer/allocator remain equally charged. Python harness and source fixtures are outside the emulated incremental workspace.',
       'No additional cache is needed for same-query known final demands. Complete original pages are not retained after compaction.',
       'Second ordinary control groups all known selected sectors by page and drains them before advancing. Same bytes/top10, one logical page visit, no lease or new API. Fullpage and selective workspace budgets are separate alternative arms, not simultaneous allocations.',
       'One visit per logical 4KiB page does not assert one physical HBF sense. Bank map, concurrent service and link costs are unmeasured.',
       'Excludes only a same-query re-fetch benefit for these frozen final candidates. Full drain transfer amplification remains; no QPS/p99 significance is inferred.'])
    a.output.mkdir(parents=True)
    (a.output/'accounting.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps({k:v for k,v in doc.items() if k not in ['per_query','scope']},indent=2))

if __name__=='__main__':main()
