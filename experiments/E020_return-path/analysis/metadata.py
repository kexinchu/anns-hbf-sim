"""Post-hoc source-level byte worksheet for the 32 B64 batches, not HBM counters.

The two ledgers collapse a uniform warp/block address to one logical scalar
per use. They differ in repeated scans, optional endpoint reads and atomics.
Units are decimal MB per query. No timing tariff is changed or added.
"""
from pathlib import Path
import csv
import json
import numpy as np

E = Path(__file__).resolve().parents[1]
X = E.parent
audit = json.loads((E/'results/owners-001/raw/summary.json').read_text())
cfg = json.loads((E/'configs/grid.json').read_text())
rows = audit['batches']
t = audit['totals']
N, U, L, P, Q, H = (t[k] for k in ('n','distinct','records','pairs','b','lists'))
B = len(rows)
assert B == 32 and Q == 2048 and t['hits'] == 19470 and cfg['shards'] == [32,128,512]
idx = [r['i'] for r in rows]
with np.load(X/'E016_batch-flow/results/gpu-001/raw/trace.npz') as z:
    d = dict(zip(z['columns'], z['data'][idx].astype('i8').T))
for k in ('n','distinct','records','b','lists','rep','lo','hits'):
    assert np.array_equal(d[k], [r[k] for r in rows])
assert np.all(d['split'] == 0)
with np.load(X/'E017_accelerator-scaling/results/ticks-001/raw/projections.npz') as z:
    mb = z['geometric'][idx, z['columns'].tolist().index('read_mb')]
    np.testing.assert_allclose(mb*1e6, d['records']*1040, rtol=1.e-12)
with (X/'E018_streaming-slots/results/gpu-001/raw/cost.csv').open() as f:
    slabs = [{k:int(v) for k,v in a.items() if not k.endswith('_ms')}
             for a in csv.DictReader(f) if a['nominal']=='64' and a['mib']=='2048']
for r in rows:
    seg = sorted((a for a in slabs if (a['rep'],a['lo'])==(r['rep'],r['lo'])),key=lambda a:a['j'])
    assert [a['j'] for a in seg] == [0,1] and all(a['lists']==r['lists'] for a in seg)
    assert sum(a['chunk_pages'] for a in seg) == r['n'] and sum(a['records'] for a in seg) == r['records']
T = sum(a['tiles'] for a in slabs)
S = len(slabs)
assert S == 2*B and sum(a['lists'] for a in slabs)==2*H
span_rows = sum(c*(m.bit_length() - (m & -m).bit_length()+1)
                for m,c in enumerate(audit['mask_hist']) if m)
assert U <= span_rows <= N*4
K = 10
# Each source-level read or write of a whole scalar is counted at operand width.
# Common fields are once per algorithm, even if GPU calibration replays a fixture.
def ledger(path, shards):
    direct = bool(shards)
    selective = path != 'full'
    staged = path == 'landed'
    a = {}
    def put(group, name, lo, hi=None):
        a[group,name] = (lo,lo if hi is None else hi)
    put('common','list_meta_upload_and_mark_read',2*16*H)
    put('common','mark_pos_read',4*L)
    put('common','page_bitmap_or32_rmw',8*L)
    # zero bits, read bits, write local, then read bits and local. No scan sums.
    put('common','bitmap_local_passes',5*4*234375*B)
    put('common','page_and_slot_writes',8*N)
    put('common','SQ_page_read_descriptor_write_read',36*N)
    put('common','CQ_write_read',16*N)
    put('common','doorbell_write',16*B)
    if selective:
        put('scheduling','list_meta_pos_slot_read',16*H+8*L)
        # A hypothetical endpoint may fuse the mask with a command, or pull
        # the 32-bit GPU sidecar once. No extra command width is guaranteed.
        put('scheduling','optional_mask_sidecar_fetch',0,4*N)
    if direct:
        put('scheduling','owner_zero_and_project_read',64*N)
        put('scheduling','owner_or64_rmw',16*L)
        put('scheduling','projected_mask_write',4*N)
        put('scheduling','owner_read_all_lanes',32*N)
        # Kernel reads a second CQ *index* array, one int per warp, four warps
        # per page. Enqueue is a hypothetical device write or fused push.
        put('scheduling','arrival_index_read_and_optional_write',16*N,20*N)
        put('scheduling','page_lookup_read',4*U)
        put('scheduling','ID_read',4*U)
        put('topk','shard_reset',8*Q*shards*K)
        put('topk','cutoff_atomicAdd_zero',8*P,16*P)
        put('topk','insert_atomicMin_rmw',0,16*K*P)
        put('topk','shard_reduce_read',8*Q*shards*K,8*Q*shards*K*K)
        put('topk','seed_read',8*Q*K,8*Q*K*K)
        put('topk','answer_and_release_write',4*Q*K+4*B)
    else:
        if selective:
            put('scheduling','row_mask_zero',4*N)
            put('scheduling','row_mask_or32_rmw',8*L)
        put('scheduling','segment_meta_read_write_ends_write',2*H*(16+16+4))
        put('scheduling','tile_meta_read',16*T)
        put('scheduling','score_pos_slot_read',8*L)
        put('scheduling','ID_read',4*L)
        put('topk','tile_write_and_reduce_read',16*T*K,8*T*K*(1+K))
        put('topk','list_write_and_reduce_read',16*2*H*K,8*2*H*K*(1+K))
        put('topk','running_seed_read_state_write_release',16*2*Q*K+4*S)
    wire = 4096*N if path=='full' else 1024*(span_rows if path=='span' else U)
    put('wire','HBF_payload_excluded_from_totals',wire)
    put('payload','vector_write',wire if not direct or staged else 0)
    put('payload','vector_read',1024*(L if not direct else U if staged else 0))
    # Each query is 512 floats. One unique read per query vs all loop operands.
    put('query','query_FP32_read',2048*Q,2048*(P if direct else L))
    for k,groups in [('common',('common',)),('path_metadata',('scheduling','topk')),
                     ('metadata',('common','scheduling','topk')),('vector_payload',('payload',)),
                     ('metadata_plus_payload',('common','scheduling','topk','payload')),
                     ('including_query',('common','scheduling','topk','payload','query'))]:
        put('subtotal',k,*(sum(v[j] for (g,_),v in a.items() if g in groups) for j in (0,1)))
    return a

cases = {k:ledger(k,0) for k in ('full','mask','span')}
for path in ('direct','landed'):
    for s in cfg['shards']:
        cases[path+str(s)] = ledger(path,s)
for case,v in cases.items():
    for k in ('path_metadata','metadata_plus_payload','including_query'):
        v['matched_delta_vs_full',k] = tuple(x-y for x,y in zip(v['subtotal',k],cases['full']['subtotal',k]))
fields = [k for a in cases.values() for k in a]
groups = ['common','scheduling','topk','wire','payload','query','subtotal','matched_delta_vs_full']
with (E/'analysis/metadata.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['category','component']+[f'{c}_{h}_MB_q' for c in cases for h in ('once','loop')])
    for group in groups:
        for key in dict.fromkeys(fields):
            if key[0] == group:
                w.writerow([*key]+[f'{n/(Q*1e6):.9f}' for v in cases.values() for n in v.get(key,(0,0))])
print('pages, vectors, logical, pairs, slabs, tiles, active lists',N,U,L,P,S,T,H)
for c,v in cases.items():
    print(c, {k:tuple(round(x/Q/1e6,5) for x in v['subtotal',k]) for k in
              ('common','path_metadata','metadata_plus_payload','including_query')})
