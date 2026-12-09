"""Arrival-window throughput and fully drained response tails, not completed-only tails."""
import numpy as np

def stream_metrics(result, metadata, slo_us=None, block_size=64, bootstrap_reps=500):
    rows=result['requests'];start=float(metadata['measurement_start_us']);end=float(metadata['measurement_end_us'])
    duration=end-start;assert duration>0
    assert len(rows)==metadata['total_requests'], 'all admitted/queued requests must finish and be represented'
    byid=sorted(rows,key=lambda r:r['request_id'])
    assert len({r['request_id'] for r in rows})==len(rows)
    arr=np.array([r['arrival_us'] for r in byid]);adm=np.array([r['admission_us'] for r in byid]);done=np.array([r['completion_us'] for r in byid])
    assert np.all(done>=adm) and np.all(adm>=arr)
    mask=np.array([r['phase']=='measure' for r in byid]);assert mask.sum()==metadata['measure_requests']
    response=done[mask]-arr[mask];service=done[mask]-adm[mask];admission=adm[mask]-arr[mask]
    completed_window=int(((done>=start)&(done<end)).sum())
    offered_window=int(((arr>=start)&(arr<end)).sum())
    backlog_start=int((arr<start).sum()-(done<start).sum())
    backlog_end=int((arr<end).sum()-(done<end).sum())
    pending_start=int(((arr<start)&(adm>=start)).sum())
    pending_end=int(((arr<end)&(adm>=end)).sum())
    qps=completed_window*1e6/duration;offered=offered_window*1e6/duration;ratio=qps/offered
    pending_growth=pending_end-pending_start
    if pending_growth>max(8,.02*offered_window) and ratio<.98:
        state='overload_evidence'
    elif pending_growth<=max(4,.005*offered_window) and ratio>=.99:
        state='no_overload_evidence_in_finite_window'
    else:
        state='finite_window_ambiguous'
    out=dict(measured_offered_qps=offered,completed_qps=qps,completion_to_offer_ratio=ratio,
        measurement_duration_us=duration,completed_in_window=completed_window,offered_in_window=offered_window,
        backlog_at_start=backlog_start,backlog_at_end=backlog_end,backlog_growth=backlog_end-backlog_start,
        external_pending_at_start=pending_start,external_pending_at_end=pending_end,pending_growth=pending_growth,
        mean_response_us=float(response.mean()),p50_response_us=float(np.quantile(response,.5)),
        p95_response_us=float(np.quantile(response,.95)),p99_response_us=float(np.quantile(response,.99)),
        max_response_us=float(response.max()),mean_service_response_us=float(service.mean()),
        p95_service_response_us=float(np.quantile(service,.95)),p99_service_response_us=float(np.quantile(service,.99)),
        mean_admission_wait_us=float(admission.mean()),p99_admission_wait_us=float(np.quantile(admission,.99)),
        unfinished_measured_at_window_end=int((done[mask]>=end).sum()),
        all_request_drain_after_window_us=max(0.,float(done.max()-end)),
        physical_drain_after_window_us=max(0.,float(result.get('global',{}).get('drain_end_us',done.max())-end)),
        stability_classification=state,
        stability_rule='finite-window diagnostic, not a proof: overload if external pending grows > max(8,2% offers) and completion/offer<.98; no evidence if pending growth<=max(4,.5% offers) and ratio>=.99; otherwise ambiguous',
        response_scope='all measured arrivals, including requests completing after measurement window; admission included',
        query_count=int(mask.sum()))
    n=len(response);quarters=np.array_split(response,4)
    out['arrival_quartile_mean_response_us']=[float(x.mean()) for x in quarters if len(x)]
    out['arrival_quartile_p99_response_us']=[float(np.quantile(x,.99)) for x in quarters if len(x)]
    out['tail_drift_last_minus_first_mean_us']=out['arrival_quartile_mean_response_us'][-1]-out['arrival_quartile_mean_response_us'][0]
    for key in ['gpu_queue_wait_us','gpu_service_us','hbf_demand_wait_us','host_hits','shared_host_hits','cross_query_inflight_merges']:
        out['mean_'+key]=float(np.mean([r.get(key,0.) for r in byid if r['phase']=='measure']))
    if slo_us is not None:
        out.update(slo_us=float(slo_us),slo_violation_fraction=float((response>slo_us).mean()),p99_meets_slo=bool(np.quantile(response,.99)<=slo_us))
    # Stationary-ish finite-window tail uncertainty; never report this as a stationary CI under overload.
    if state=='no_overload_evidence_in_finite_window' and n>=4*block_size and bootstrap_reps:
        blocks=[response[i:i+block_size] for i in range(0,n,block_size)]
        rng=np.random.default_rng(20261117);samples=[]
        for _ in range(bootstrap_reps):
            draw=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])[:n]
            samples.append(np.quantile(draw,[.95,.99]))
        ci=np.quantile(samples,[.025,.975],axis=0)
        out['response_tail_block_bootstrap_ci95_us']={'p95':ci[:,0].tolist(),'p99':ci[:,1].tolist()}
        out['bootstrap_scope']=f'nonoverlapping arrival-order blocks of {block_size}; finite empirical query mix; excludes hardware/model uncertainty'
    else:out['bootstrap_scope']='not estimated: too short or overloaded/ambiguous; raw tails and seed ranges remain descriptive'
    return out

def closed_loop_metrics(result,warmup_requests):
    rows=sorted(result['requests'],key=lambda r:r['request_id'])
    ordered=sorted(rows,key=lambda r:r['completion_us'])
    assert 0<warmup_requests<len(rows)
    start=ordered[warmup_requests-1]['completion_us'];end=ordered[-1]['completion_us']
    measured=ordered[warmup_requests:];service=np.array([r['completion_us']-r['admission_us'] for r in measured])
    return dict(completed_qps=len(measured)*1e6/(end-start),mean_active_latency_us=float(service.mean()),p95_active_latency_us=float(np.quantile(service,.95)),p99_active_latency_us=float(np.quantile(service,.99)),scope='all arrivals queued at zero, fixed active cap; service after admission only, not open-loop response latency',requests=len(measured))
