"""Independent CPU audit of an immutable E029 live run, including two-stage service."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from baselines import ROOT, media_ticks


class Wave(NamedTuple):
    pages: int
    useful: int
    span_bytes: int
    full_ticks: int
    span_ticks: int

    def duration(self, span):
        return self.span_ticks if span else self.full_ticks


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).view("u1")).hexdigest()


def span_ticks(pages, byte_count):
    """W1, whole wave fits QD; order simultaneous returns by original page order."""
    if not len(pages):
        return 0
    banks = pages % 20000
    order = np.argsort(banks, kind="stable")
    boundaries = np.r_[True, np.diff(banks[order]) != 0]
    indices = np.arange(len(order))
    ranks = np.empty_like(order)
    ranks[order] = indices - np.maximum.accumulate(indices * boundaries) + 1
    channels = pages % 16
    free = np.zeros(16, dtype="i8")
    assert not np.any(byte_count % 64)
    for rank in range(1, ranks.max()+1):
        group = ranks == rank
        payload_ticks = np.zeros(16, dtype="i8")
        np.add.at(payload_ticks, channels[group], byte_count[group] // 64)
        active = payload_ticks > 0
        free[active] = np.maximum(free[active], 60000 * rank) + payload_ticks[active]
    return int(free.max())


def needed(ids, records, first, base):
    unique_ids = np.unique(ids[ids >= first])
    pages, first_index = np.unique(unique_ids // records, return_index=True)
    if not len(pages):
        return pages, pages.copy(), 0, pages.copy()
    last_index = np.r_[first_index[1:] - 1, len(unique_ids)-1]
    chunk = 4096 // records
    span = (unique_ids[last_index] - unique_ids[first_index] + 1) * chunk
    assert np.all(span <= 4096) and np.all(span >= chunk)
    masks = np.bitwise_or.reduceat(1 << (unique_ids % records), first_index)
    return pages + base, span, len(unique_ids)*chunk, masks


def self_test():
    pages, spans, payload, masks = needed(np.array([24,31,24,32,0]),8,24,100)
    np.testing.assert_array_equal(pages,[103,104])
    np.testing.assert_array_equal(masks,[129,1])
    np.testing.assert_array_equal(spans,[4096,512])
    assert payload==1536
    # 40,000 shares bank 0 with 0; channel 0 takes both responses from bank 0 and 16.
    assert span_ticks(np.array([0,16,40000]),np.array([512,1024,4096]))==120064
    # One overloaded channel still transmits first-rank results when a second rank arrives.
    pages=np.r_[np.arange(1200)*16,20000]
    assert span_ticks(pages,np.full(len(pages),4096))==60000+len(pages)*64


def audit(raw, distances, replay=None, earlier=None):
    summary = json.loads((raw/'summary.json').read_text())
    n = int(summary['queries_per_pass'])
    passes = int(summary['passes'])
    with (raw/'batches.csv').open() as f:
        rows = list(csv.DictReader(f))
    arms = sorted({r['policy'] for r in rows})
    simulated = {}
    if replay:
        with replay.open() as f:
            sim_rows = list(csv.DictReader(f))
        simulated = {(int(r['pass']), int(r['batch']), r['policy']): r for r in sim_rows}
        assert len(simulated)==len(rows)==len(sim_rows)
    assert len(rows) == passes * (n//4) * len(arms)
    with np.load(raw/'pages.npz') as d:
        traces = {k:d[k] for k in d.files}
    for kind in ['code', 'raw']:
        offsets = traces[kind+'_offsets']
        assert len(offsets)==len(rows)+1 and offsets[0]==0
        assert np.all(np.diff(offsets) >= 0) and offsets[-1]==len(traces[kind+'_pages'])
    with np.load(raw/'outputs.npz') as d:
        short, final, scores, top, expected = [d[k] for k in ['short_ids','final_ids','scores','top10','truth']]
        cpu_top = d['cpu_top10'] if 'cpu_top10' in d.files else None
    queries = np.load(ROOT/'build/laion-ivf/graph-v1/query.npy',mmap_mode='r')[:n]
    gt = np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:256+n, :10]
    assert summary['query_hash']==digest(queries)
    np.testing.assert_array_equal(gt,expected)
    with np.load(ROOT/'build/tier-frontier/ivf/30m.p350.w256.n1024.npz') as d:
        # The archive carries two passes; the archived 1024-query first pass is the live comparison.
        old_top = d['answers'][:n]
        old_ids = d['candidates'][:n]
    def drift(a, ref):
        return int(np.any(a != np.tile(ref,(passes,1)),axis=1).sum())
    assert short.shape==(n*passes,512) and final.shape==scores.shape==(n*passes,256)
    assert np.isfinite(scores).all() and top.shape==(n*passes,10)
    for ids in short,final:
        assert np.all((0<=ids)&(ids<30_000_000))
        assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    for preliminary,refined in zip(short,final):
        assert np.isin(refined,preliminary,assume_unique=True).all()
    ordered = np.argsort(scores,axis=1,kind='stable')[:,:10]
    np.testing.assert_array_equal(top,np.take_along_axis(final,ordered,axis=1))
    if distances:
        source=np.memmap(ROOT/'build/laion-ivf/scale/data/30m.f16',mode='r',dtype='f2',shape=(30_000_000,512))
        for q in np.linspace(0, n*passes-1, min(n*passes,16), dtype=int):
            cpu=((source[final[q]].astype('f4')-queries[q%n])**2).sum(1)
            np.testing.assert_allclose(cpu,scores[q],rtol=2e-6,atol=1e-6)
            ranked = np.argsort(cpu,kind='stable')[:10]
            if cpu_top is not None:
                np.testing.assert_array_equal(cpu_top[q],final[q,ranked])
            np.testing.assert_allclose(cpu[ordered[q]],cpu[ranked],rtol=2e-6,atol=1e-6)
    np.testing.assert_equal(drift(top,old_top),int(summary['historical_top10_order_changed_queries']))
    np.testing.assert_equal(drift(final,old_ids),int(summary['historical_candidate_order_changed_queries']))
    hits=(top[:,:,None]==np.tile(gt,(passes,1))[:,None,:]).any(2).sum(1)
    assert int(summary['peak_bytes']) < 7*(1<<30)
    results = {arm:[] for arm in arms}
    for b in range(n*passes//4):
        r = slice(4*b,4*b+4)
        cross = rows[b*len(arms):(b+1)*len(arms)]
        assert sorted(row['policy'] for row in cross)==arms
        expect = {'code':needed(short[r],8,6_500_000,7_500_000),
                  'raw':needed(final[r],4,0,0)}
        media={}
        for kind,(page,span,used,_) in expect.items():
            full=media_ticks(page)
            assert full==span_ticks(page,np.full(len(page),4096))
            media[kind] = Wave(len(page), used, int(span.sum()), full, span_ticks(page,span))
        combined = Wave(*(sum(pair) for pair in zip(media['code'], media['raw'])))
        for j,row in enumerate(cross):
            idx=b*len(arms)+j
            assert int(row['trace_index'])==idx and int(row['nq'])==4
            assert int(row['pass'])==b//(n//4) and int(row['batch'])==b%(n//4)
            assert int(row['query_start'])==256+4*(b%(n//4))
            assert int(row['correct_hits'])==hits[r].sum()
            if cpu_top is not None:
                assert int(row['cpu_top10_exact_rows'])==np.all(cpu_top[r]==top[r],axis=1).sum()
            assert row['short_hash']==digest(short[r]) and row['scores_hash']==digest(scores[r])
            assert row['candidates_hash']==digest(final[r]) and row['top10_hash']==digest(top[r])
            for kind,(page,spans,used,masks) in expect.items():
                lo,hi=traces[kind+'_offsets'][idx:idx+2]
                np.testing.assert_array_equal(traces[kind+'_pages'][lo:hi],page)
                assert int(row[kind+'_useful_bytes'])==used
                if kind+'_masks' in traces:
                    np.testing.assert_array_equal(traces[kind+'_masks'][lo:hi],masks)
                if kind+'_transferred_bytes' in row:
                    wire = int(spans.sum()) if row['policy']=='device_span' else 4096*len(page)
                    assert int(row[kind+'_transferred_bytes'])==wire
            scan,wall,proxy1,proxy2,sw = [float(row[k]) for k in ['scan_us','post_scan_wall_us','proxy_code_us','proxy_raw_us','sw_us']]
            assert np.isclose(sw,scan+wall-proxy1-proxy2,rtol=1e-10)
            arm=row['policy']
            span = arm.endswith('_span')
            service = combined.duration(span)/3000
            if simulated:
                sim = simulated[int(row['pass']),int(row['batch']),arm]
                code, raw_wave = media['code'], media['raw']
                assert int(sim['sense_reads']) == combined.pages
                assert int(sim['code_ticks']) == code.duration(span)
                assert int(sim['raw_ticks']) == raw_wave.duration(span)
                assert int(sim['active_ticks']) == combined.duration(span)
                assert int(sim['returned_bytes']) == (combined.span_bytes if span else combined.pages*4096)
                assert int(sim['useful_bytes']) == combined.useful
                assert int(sim['peak_qd']) == max(code.pages,raw_wave.pages)
                assert abs(int(sim['software_ticks'])-sw*3000) < 2
                assert int(sim['service_ticks']) == int(sim['software_ticks'])+int(sim['active_ticks'])
            plan=float(row['plan_code_us'])+float(row['plan_raw_us'])
            results[arm].append(dict(total_us=sw+service, media_us=service,
                                     inclusive_us=scan+wall+service, plan_us=plan, scan_us=scan,
                                     code_pages=media['code'].pages, raw_pages=media['raw'].pages,
                                     **combined._asdict()))
    report = {}
    times = {}
    for arm, samples in results.items():
        totals = {key:sum(s[key] for s in samples) for key in samples[0]}
        times[arm] = np.array([s['total_us'] for s in samples])
        wall_us = totals['total_us']
        media_us = totals['media_us']
        passes_qps = [n*1e6/g.sum() for g in np.array_split(times[arm],passes)]
        report[arm] = dict(qps=n*passes*1e6/wall_us, passes_qps=passes_qps,
                           active_fraction=media_us/wall_us, batch_p95_us=np.percentile(times[arm],95),
                           keep_proxy_qps=n*passes*1e6/totals['inclusive_us'],
                           mean_plan_us=totals['plan_us']/len(samples),
                           mean_scan_us=totals['scan_us']/len(samples), mean_media_us=media_us/len(samples),
                           scan_fraction=totals['scan_us']/wall_us,
                           removing_media_gain=media_us/(wall_us-media_us),
                           pages=totals['pages'], useful_bytes=totals['useful'], span_bytes=totals['span_bytes'],
                           full_ticks=totals['full_ticks'], span_ticks=totals['span_ticks'],
                           code_pages=totals['code_pages'], raw_pages=totals['raw_pages'],
                           useful_active_GBs=totals['useful']/media_us/1000,
                           useful_end_GBs=totals['useful']/wall_us/1000)
    relative={}
    for before,after in [('host','device'),('native_host','device'),('device','device_span')]:
        if before not in results or after not in results:
            continue
        old, new = times[before], times[after]
        paired = old - new
        rng=np.random.default_rng(240)
        ix=rng.integers(n//4,size=(5000,n//4))
        old_trace=old.reshape(passes,-1).sum(0)
        new_trace=new.reshape(passes,-1).sum(0)
        draws=old_trace[ix].sum(1)/new_trace[ix].sum(1)-1
        relative[before+'_to_'+after]=dict(qps_gain=old_trace.sum()/new_trace.sum()-1,
                                            clustered_bootstrap_ci=list(np.quantile(draws,[.025,.975])),
                                            mean_paired_saved_us=paired.mean(),
                                            percent_paired_positive=100*(paired>0).mean())
    if 'device' in results and 'device_span' in results:
        # All measured software, including page grouping, is identical by construction in this counterfactual.
        device = report['device']
        saved = (device['full_ticks']-device['span_ticks'])/3000
        relative['span_fixed_software']=dict(mean_media_saved_us=saved/len(times['device']),
                                             predicted_qps_gain=saved/(times['device'].sum()-saved))
    result=dict(arms=report,relative=relative,queries=n,passes=passes,hits=int(hits.sum()),recall=hits.mean()/10,
                changed_historical_top_order=drift(top,old_top),
                changed_historical_candidate_order=drift(final,old_ids),
                changed_historical_candidate_set=drift(np.sort(final),np.sort(old_ids)),
                unmerged_cold_reads=int((short>=6_500_000).sum()),unmerged_raw_reads=final.size,
                per_query_cold_pages=sum(len(np.unique(a[a>=6_500_000]//8)) for a in short),
                per_query_raw_pages=sum(len(np.unique(a//4)) for a in final),
                peak_gib=int(summary['peak_bytes'])/2**30)
    if earlier:
        # Read only completed device records. The earlier mmap specimen may end in a partial CSV line.
        with earlier.open() as f:
            samples = {(int(r['pass']),int(r['batch'])):r for r in csv.DictReader(f)
                       if r.get('policy')=='device' and r.get('raw_transferred_bytes')}
        overlap = identical_short = identical_top = 0
        for row in rows:
            key = (int(row['pass']),int(row['batch']))
            if row['policy'] != 'device' or key not in samples:
                continue
            overlap += 1
            ref = samples[key]
            if row['top10_hash'] == ref['top10_hash']:
                identical_top += 1
            if row['short_hash'] == ref['short_hash']:
                identical_short += 1
                for field in ('scores_hash','top10_hash','candidates_hash','code_useful_bytes','raw_useful_bytes'):
                    assert row[field] == ref[field]
        result['same_source_fixture_check']=dict(overlap_batches=overlap,
              identical_short_batches=identical_short, identical_top10_batches=identical_top)
    if passes == 2:
        result['between_live_passes'] = {
            name:int(np.any(value[:n] != value[n:],axis=1).sum())
            for name,value in [('short_order',short),('candidate_order',final),
                               ('candidate_set',np.sort(final)),('top10_order',top)]}
    if cpu_top is not None:
        result['gpu_cpu_top10_changed_rows']=int(np.any(cpu_top!=top,axis=1).sum())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('--sample-distances',action='store_true')
    parser.add_argument('--replay',type=Path,help='replay_batches.csv from peer simulator')
    parser.add_argument('--earlier',type=Path,help='earlier mmap batches.csv for output checks only')
    a=parser.parse_args()
    self_test()
    print(json.dumps(audit(a.raw,a.sample_distances,a.replay,a.earlier),indent=2))
