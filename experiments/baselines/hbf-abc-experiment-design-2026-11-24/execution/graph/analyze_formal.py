"""Read completed graph runs; verify accounting before extracting comparisons."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np

def analyze(path):
    s=json.loads((path/'summary.json').read_text());gpu_ps=0;media={'L3':0,'P3':0};phase_ms={};known_violations=0
    producers={};miss_producers={}
    clocks={'L3':0,'P3':0};arrival=dict(clocks);latencies={'L3':[],'P3':[]};window=0;finished=set()
    with (path/'timeline.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['type']=='gpu_phase':
                dt=round((r['gpu_ms'] or 0)*1e9);gpu_ps+=dt
                for mode in clocks:clocks[mode]+=dt
                phase_ms[r['name']]=phase_ms.get(r['name'],0)+(r['gpu_ms'] or 0)
                if r['name']=='exact_rerank':
                    q=r['query'];assert q in s['windows'][window]['query_ids'] and q not in finished
                    finished.add(q)
                    for mode in clocks:latencies[mode].append(dict(query=q,completion_ps=clocks[mode],arrival_ps=arrival[mode],latency_ms=(clocks[mode]-arrival[mode])/1e9))
                    if len(finished)==len(s['windows'][window]['query_ids']):
                        window+=1;finished=set();arrival=dict(clocks)
            elif r['type']=='window_read_barrier':
                mode=r['model'];assert clocks[mode]==r['submit_ps'];clocks[mode]=r['complete_ps']
                media[mode]+=r['complete_ps']-r['submit_ps']
            elif r['type']=='cache_classification':
                known_violations+=sum(r['address_known_ps'][m]>r['miss_decision_ready_ps'][m] for m in r['address_known_ps'])
                if r['miss_objects']:miss_producers.setdefault(r['query'],set()).add(r['address_known_ps']['L3'])
            elif r['type']=='algorithm_read':
                producers.setdefault(r['query'],set()).add(r['original_address_known_ps']['L3'])
    assert known_violations==0
    assert window==len(s['windows']) and not finished
    physical=sum(w['actual_union_payload_bytes'] for w in s['windows'])
    delivery=sum(w['actual_union_delivery_bytes'] for w in s['windows'])
    models={}
    for mode,m in s['models'].items():
        assert m['now_ps']==gpu_ps+media[mode],(path,mode,m['now_ps'],gpu_ps+media[mode])
        assert m['counters']['logical_bytes']==physical
        assert m['counters']['delivery_bytes']==delivery
        models[mode]=dict(conditional_total_ms=m['now_ps']/1e9,modeled_read_path_ms=media[mode]/1e9,
            read_path_fraction=media[mode]/m['now_ps'],remove_read_path_fixed_compute_upper_bound=m['now_ps']/gpu_ps,
            conditional_reference_qps=s['config']['count']/(m['now_ps']/1e12),counters=m['counters'],
            conditional_query_latency_ms_quantiles=dict(zip(['p50','p95','p99'],map(float,np.quantile([r['latency_ms'] for r in latencies[mode]],[.5,.95,.99])))),
            conditional_query_completions=latencies[mode])
    ids=np.load(path/'answers.npy');dist=np.load(path/'distances.npy');assert ids.shape==(s['config']['count'],10)
    assert np.isfinite(dist).all() and all(len(np.unique(row))==10 for row in ids)
    return dict(path=str(path),config=s['config'],recall_at_10=s['recall_at_10'],answers_sha256=s['answers_sha256'],
        source_sha256=s['source_sha256'],gpu_event_envelope_ms=gpu_ps/1e9,phase_event_envelopes_ms=phase_ms,
        functional_PCIe_H2D_ms=sum(w['pci_h2d_ms'] for w in s['windows']),models=models,
        functional_PCIe_feedback_D2H_ms=sum(w.get('pci_feedback_d2h_ms',0) for w in s['windows']),
        logical_requested_payload_bytes_before_cache_and_union=sum(q['payload_bytes'] for w in s['windows'] for q in w['per_query']),
        actual_union_payload_bytes=physical,actual_union_delivery_bytes=delivery,
        per_window=[dict(query_ids=w['query_ids'],gpu_event_ms=w['gpu_event_ms'],physical_delivery_bytes=w['actual_union_delivery_bytes'],
            cache_hits=sum(q['cache_hits'] for q in w['per_query']),generator_read_barriers_mean=float(np.mean([q['rounds'] for q in w['per_query']])),
            semantic_address_producer_stages_mean=float(np.mean([len(producers.get(q,set())) for q in w['query_ids']])),
            address_producer_stages_with_actual_misses_mean=float(np.mean([len(miss_producers.get(q,set())) for q in w['query_ids']])),
            conservative_budget_bytes=w['conservative_peak_budget_bytes']) for w in s['windows']],
        peak_RMM_bytes=s['peak_gpu_pool_and_native_bytes'],payload_cache=s['payload_cache'],
        memory_pass=max(w['conservative_peak_budget_bytes'] for w in s['windows'])<=s['config']['budget_gib']*1024**3,
        barrier_semantics='generator read barriers include tile admission; they are not semantic dependencies. A known-region tiles share one producer stage.',
        scope='actual GPU-event envelopes plus uncalibrated serial-window media model; not kernel busy time, hardware HBF, or strongest async baseline')

def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[]
    for f in sorted(a.suite.glob('*/summary.json')):
        if 'profile' not in f.parent.name and 'trace' not in f.parent.name:rows.append(analyze(f.parent))
    assert rows,'no completed runs'
    result=dict(runs=rows,scope='Each row accounting verified; incomplete/failed directories are not silently labeled complete',
        completed_directories=[str(f.parent) for f in sorted(a.suite.glob('*/summary.json'))],
        warning='A larger conditional GPU envelope does not establish intrinsic GPU limits; compare Nsight kernels and native implementation. Per-window cache state and resident-index baseline differ.')
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps(dict(verified_runs=len(rows),out=str(a.out))))

if __name__=='__main__':main()
