#!/usr/bin/env python3
"""Offline native page-wave analysis; never launch a search or touch its index."""
import argparse,csv,hashlib,json,statistics,struct
from collections import defaultdict
from pathlib import Path

TIMES=('submit_begin_ns','submit_end_ns','compute_end_ns','wait_end_ns')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))
def mean(xs):return statistics.mean(xs) if xs else 0
def load_bin(p):
    raw=p.read_bytes();n,k=struct.unpack('<II',raw[:8])
    assert len(raw)==8+n*k*4,(p,len(raw),n,k)
    return n,k,raw[8:]

def analyze(case_dir,output,page_offsets=None,timing_case=None,timing_prefix=False):
    assert not output.exists(),'Preserve existing analysis; use a new output directory'
    config=json.loads((case_dir/'case.json').read_text())
    L=int(config['L']);meta=json.loads((case_dir/f'native_L{L}.json').read_text())
    stats=read_csv(case_dir/f'native_L{L}.csv');events=read_csv(case_dir/f'timeline_L{L}.csv')
    original_summary=json.loads((case_dir/'summary.json').read_text()) if (case_dir/'summary.json').exists() else {}
    if (case_dir/'run.json').exists():
        run=json.loads((case_dir/'run.json').read_text())
        assert run['exit_code']==0 and not run.get('timed_out',False),'Failed execution is not an admissible profile'
    n=int(meta['queries']);assert n==len(stats)<=32
    stat_by_q={int(r['query_local_id']):r for r in stats};assert set(stat_by_q)==set(range(n))
    pages=int(config.get('page_cache_pages',0));cached=set();cache_doc=None;cache_file=None
    if pages:
        cache_doc=original_summary.get('page_cache_artifact')
        if not cache_doc:
            metadata_path=Path(config['page_cache_artifact'])
            assert metadata_path.exists(),'Supply case summary with its frozen page-cache metadata'
            cache_doc=json.loads(metadata_path.read_text())
        cache_file=page_offsets or Path(config['page_cache_artifact']).parent/'page_offsets.bin'
        assert cache_file.exists(),'Cached profile needs the exact frozen page_offsets.bin; pass --page-offsets'
        assert sha(cache_file)==cache_doc['page_offsets_sha256'],'Wrong cache ranking artifact'
        raw=cache_file.read_bytes();magic,available=struct.unpack('<II',raw[:8])
        assert magic==0x31504342 and len(raw)==8+available*8 and 0<pages<=available
        ranked=struct.unpack('<'+'Q'*available,raw[8:]);cached=set(ranked[:pages])
        assert len(cached)==pages and all(x>=4096 and x%4096==0 for x in cached)

    grouped=defaultdict(list)
    for e in events:
        q,w=int(e['query_local_id']),int(e['io_wave'])
        assert q in stat_by_q and w>=0 and int(e['read_bytes'])==4096
        grouped[q,w].append(e)
    waves=[];queries=[]
    counters_present=all(k in r for r in stats for k in ['physical_pages','completed_pages','page_cache_hits','physical_io_batches'])
    assert not pages or counters_present,'Cannot accept inferred cache misses without actual submission/completion counters'
    for q in range(n):
        r=stat_by_q[q];keys=sorted(k for k in grouped if k[0]==q)
        assert [w for _,w in keys]==list(range(int(r['nonempty_io_batches'])))
        q_waves=[];previous_wait=None;between_ns=0;offsets=[]
        for _,w in keys:
            es=grouped[q,w];timestamp_sets={tuple(int(e[k]) for k in TIMES) for e in es}
            assert len(timestamp_sets)==1,(q,w,'Per-page timestamp copies disagree')
            begin,submitted,computed,waited=next(iter(timestamp_sets))
            assert begin<=submitted<=computed<=waited
            if previous_wait is not None:
                assert begin>=previous_wait,(q,w,'One query has overlapping native sequential waves')
                between_ns+=begin-previous_wait
            previous_wait=waited
            addresses=[int(e['read_offset']) for e in es]
            assert all(addr>=4096 and addr%4096==0 for addr in addresses)
            offsets.extend(addresses)
            hits=sum(addr in cached for addr in addresses);misses=len(es)-hits
            item=dict(query_local_id=q,io_wave=w,logical_pages=len(es),logical_bytes=4096*len(es),
                cache_hits=hits,actual_miss_pages=misses,actual_submitted_bytes=4096*misses,
                physical_nonempty_wave=int(misses>0),submit_begin_ns=begin,submit_end_ns=submitted,
                compute_end_ns=computed,wait_end_ns=waited,submit_interval_ns=submitted-begin,
                post_submit_compute_interval_ns=computed-submitted,
                potential_overlap_compute_interval_ns=(computed-submitted) if misses else 0,
                wait_interval_ns=waited-computed,miss_wait_interval_ns=(waited-computed) if misses else 0,
                all_hit_wait_call_overhead_ns=(waited-computed) if not misses else 0,
                traced_wave_span_ns=waited-begin)
            assert item['submit_interval_ns']+item['post_submit_compute_interval_ns']+item['wait_interval_ns']==item['traced_wave_span_ns']
            waves.append(item);q_waves.append(item)
        logical=len(offsets);hits=sum(w['cache_hits'] for w in q_waves);misses=logical-hits
        physical_waves=sum(w['physical_nonempty_wave'] for w in q_waves)
        assert logical==int(r['n_4k'])
        if counters_present:
            assert misses==int(r['physical_pages'])==int(r['completed_pages']),(q,'Submission/completion disagreement')
            assert hits==int(r['page_cache_hits']) and physical_waves==int(r['physical_io_batches'])
        total_span=sum(w['traced_wave_span_ns'] for w in q_waves)
        wrapper_us=float(r['wrapper_us']);outside_us=wrapper_us-total_span/1000
        assert outside_us>=-1e-3,(q,'Wave spans exceed wrapper duration')
        item=dict(query_local_id=q,wrapper_us=wrapper_us,native_total_us=float(r['total_us']),
            logical_pages=logical,logical_bytes=logical*4096,unique_logical_pages=len(set(offsets)),
            actual_miss_pages=misses,actual_submitted_bytes=misses*4096,cache_hits=hits,
            native_node_cache_hits=int(r.get('n_cache_hits',0)),logical_nonempty_waves=len(q_waves),
            physical_nonempty_waves=physical_waves,between_recorded_wave_gaps_us=between_ns/1000,
            outside_traced_wave_spans_us=max(0,outside_us),initial_navigation_us=None,
            first_submit_ns=q_waves[0]['submit_begin_ns'] if q_waves else None,
            last_wait_end_ns=q_waves[-1]['wait_end_ns'] if q_waves else None)
        for field in ['submit_interval_ns','post_submit_compute_interval_ns','potential_overlap_compute_interval_ns',
            'wait_interval_ns','miss_wait_interval_ns','all_hit_wait_call_overhead_ns','traced_wave_span_ns']:
            item[field.replace('_ns','_us')]=sum(w[field] for w in q_waves)/1000
        queries.append(item)

    paired=None
    if timing_case:
        timing_config=json.loads((timing_case/'case.json').read_text())
        assert timing_config.get('kind')=='timing','Reference arm must be an actual timing case'
        for field in ['L','width','threads','method','mem_L','nav_percent','cache_nodes','use_ratio','page_cache_pages',
                      'page_cache_artifact','cache_artifact','cold','cpus','cache_train','index']:
            assert config.get(field)==timing_config.get(field),(field,'Timing/profile settings differ')
        assert config.get('binary_sha256') and config['binary_sha256']==timing_config.get('binary_sha256'),'Timing/profile binary identity is missing or differs'
        paired={}
        for suffix in ['idx_uint32.bin','dists_float.bin']:
            p=case_dir/f'native_{L}_{suffix}';t=timing_case/f'native_{L}_{suffix}'
            pn,pk,pr=load_bin(p);tn,tk,tr=load_bin(t);assert pn==n and pk==tk
            assert tn==pn or (timing_prefix and tn>=pn),'Different cohorts require explicit --timing-prefix and verified prefix mapping'
            assert pr==tr[:len(pr)],'Timing/profile outputs differ; do not combine them'
            paired[suffix]={'profile_sha256':sha(p),'timing_file_sha256':sha(t),'matched_rows':n,'timing_rows':tn}
    summary=dict(queries=n,waves=len(waves),method=config.get('method'),config=config,
        actual_recall_at_10=original_summary.get('recall_at_10'),
        physical_counter_reconciliation='verified actual submissions, completions, hits and nonempty miss batches' if counters_present else 'legacy no-page-cache case: physical bytes inferred from logical request ledger; no separate completion counters in CSV',
        cache_page_count=pages,cache_offsets_sha256=sha(cache_file) if cache_file else None,
        query_begin_timestamp_available=False,initial_navigation_us=None,timing_output_parity=paired,
        source_hashes={p.name:sha(p) for p in [case_dir/'case.json',case_dir/f'native_L{L}.json',case_dir/f'native_L{L}.csv',case_dir/f'timeline_L{L}.csv',case_dir/'run.json',case_dir/'summary.json'] if p.exists()},
        analysis_script_sha256=sha(Path(__file__)),
        definitions={
            'wait_interval':'wait_end_ns - compute_end_ns, once per query/wave, never multiplied by page count',
            'submit_interval':'submit_end_ns - submit_begin_ns; includes reader cache lookup/copy, miss preparation and aio submission where present',
            'post_submit_compute_interval':'compute_end_ns - submit_end_ns; previous-page mate/native node-cache work before get_events, not on-core CPU time',
            'potential_overlap_compute_interval':'post-submit interval only for waves with actual misses; overlap opportunity, not proven device/CPU overlap duration',
            'miss_wait_interval':'get_events call interval for waves with misses; includes host scheduling/syscall overhead, not isolated device service',
            'outside_traced_wave_spans':'wrapper duration minus unique traced spans; includes pre-first-I/O setup/navigation, between-wave work, cached-only loops, tail and scheduling; cannot isolate navigation',
            'physical_nonempty_waves':'native batches containing actual storage misses; not full semantic DAG depth',
            'parallelism':'Per-query durations are not additive into batch wall time because queries overlap',
            'cohort':'These <=32 query timelines are diagnostics; they do not estimate the full test cohort without separate evidence'})
    for field in ['logical_bytes','actual_submitted_bytes','cache_hits','logical_nonempty_waves','physical_nonempty_waves',
                  'submit_interval_us','post_submit_compute_interval_us','potential_overlap_compute_interval_us','wait_interval_us',
                  'miss_wait_interval_us','all_hit_wait_call_overhead_us','outside_traced_wave_spans_us','between_recorded_wave_gaps_us']:
        summary[field+'_mean']=mean([q[field] for q in queries])
    output.mkdir(parents=True)
    for name,rows in [('per_wave.csv',waves),('per_query.csv',queries)]:
        if rows:
            with (output/name).open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--page-offsets',type=Path);p.add_argument('--timing-case-dir',type=Path);p.add_argument('--timing-prefix',action='store_true')
    a=p.parse_args();result=analyze(a.case_dir,a.output,a.page_offsets,a.timing_case_dir,a.timing_prefix)
    print(json.dumps({k:result[k] for k in ['queries','waves','logical_bytes_mean','actual_submitted_bytes_mean','wait_interval_us_mean','query_begin_timestamp_available','physical_counter_reconciliation']},indent=2))
