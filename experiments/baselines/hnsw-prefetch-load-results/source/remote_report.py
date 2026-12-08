"""Numerical analysis and figure creation stay on the authorized remote host."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote only')
from pathlib import Path
import json,csv
import numpy as np
R=Path(__file__).resolve().parent
f=json.loads((R/'remote_frozen_selection.json').read_text())['selections']
index=json.loads((R/'remote_fresh_index.json').read_text())
op=R/'remote_oracle_budget_fresh.json';oracle=json.loads(op.read_text()) if op.exists() else {}
def lookup(layout,spec):
    clean={k:v for k,v in spec.items() if k not in ('ledger','cache_plan','validation_us')}
    return index[layout][json.dumps(clean,sort_keys=True)]
def paired(base,other):
    a=np.array([x['time_us'] for x in json.loads(Path(base['rows_file']).read_text())['rows']]);b=np.array([x['time_us'] for x in json.loads(Path(other['rows_file']).read_text())['rows']])
    rng=np.random.default_rng(98271);d=a-b
    boot=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)])
    return float(d.mean()),[float(x) for x in np.quantile(boot,[.025,.975])]
rows=[];lines=['# Remote matched-budget HNSW prefetch results','',f'Host: {HOST}; artifacts: {R}.', '', 'All values combine measured remote A6000 GPU component costs with modeled HBF I/O. These are not measured HBF end-to-end latencies. Common exact-vector work is charged, cached early work credited, graph controller idealized equally. Query preparation is charged once at its first active approximate wave and overlaps only issued I/O.', '', '| Layout | Pool MiB | Method | Latency us | Saved vs strong ordinary | 95% paired CI us | Two-hop residual captured |','|---|---:|---|---:|---:|---|---:|']
setup=['','Dataset and training: SIFT1M, 1,000,000 128-dimensional FP32 vectors; HNSW M=16, efSearch=64, k=10. Codebooks/PCA are fit on 50,000 database vectors. PQ-t calibration uses only the original 4,096 training queries (64 visited-vector pairs per query); train-hot page maps use those training queries. Validation uses 256 queries (32-query screens), followed by a content-disjoint 1,024-query fresh test excluding 8,448 previously used IDs and a duplicate-content alias. Fresh recall@10 is 0.959863; trace answers agree with native FAISS on all fresh queries. Prefetch changes timing only, preserving the exact search trace.','', 'HBF model: 4,096-byte pages containing eight vectors; 256 banks, 16 channels, two FIFO page-buffer slots per bank, 32 credits per channel; sense=2.72 us, channel throughput=24,000 bytes/us. Bank hit avoids sense but still transfers a complete page (0.170667 us absent contention). Requests are nonpreemptive and share finite queues/credits; wrong speculative reads are drained and charged. Result latency and trailing drain are separate. Main incremental memory pools are 8/16/32 MiB at query concurrency one.','']
lines[6:6]=setup
for layout,pools in f.items():
 for pool,families in pools.items():
    basefam=min(('ordinary','cached_exact'),key=lambda x:families[x]['validation_us']);base=lookup(layout,families[basefam]);bt=base['summary']['time_us']
    refs=oracle.get(layout,{}).get(pool,{})
    ots=[refs[k]['summary']['time_us'] for k in ('full_pool','perfect_nextparent') if k in refs]
    ot=min(ots) if ots else None
    # Oracle includes ability to imitate baseline, so cap the achieved reference by baseline.
    ot=min(bt,ot) if ot is not None else None
    for fam in ('ordinary','cached_exact','pq','pca'):
        entry=lookup(layout,families[fam]);t=entry['summary']['time_us'];delta,ci=paired(base,entry)
        cap=(bt-t)/(bt-ot) if ot is not None and bt-ot>1e-9 else None
        row={'layout':layout,'pool_mib':pool,'family':fam,'method':families[fam]['method'],'mode':('non-ready top-k / ready queue8' if families[fam].get('skip_ready_frontier') and families[fam].get('mode')=='standalone' else families[fam].get('mode')),'strong_baseline':basefam,'latency_us':t,'saved_us':delta,'saved_pct':100*delta/bt,'saved_ci95_us':ci,'oracle_us':ot,'oracle_capture':cap,'senses':entry['summary'].get('senses'),'wrong_prefetch_bytes':entry['summary'].get('wrong_prefetch_bytes'),'ledger':entry['ledger'],'cache_plan':entry['cache_plan'],'initialization_bytes':entry.get('initialization_bytes'),'metrics':{k:entry['summary'].get(k,0) for k in ('prefetch_issued','prefetch_useful','wrong_prefetch','wrong_prefetch_senses','wrong_prefetch_bytes','demand_spec_slot_pressure_us','demand_spec_bank_block_us','demand_spec_link_block_us','bank_evictions','prefetch_bank_evictions','host_evictions','prefetch_host_evictions','max_host_pages','max_bank_resident_pages','code_gather_bytes','prepare_charged_us','policy_overhead_us','exact_at_barrier_us','early_exact_vectors','approx_scored_vectors','approx_skipped_waves','ready_frontier_skips','waves','p95_us','p99_us')}}
        rows.append(row);lines.append(f"| {layout} | {pool} | {row['method']} ({row['mode']}) | {t:.2f} | {100*delta/bt:.2f}% | [{ci[0]:.2f}, {ci[1]:.2f}] | {100*cap:.1f}% |" if cap is not None else f"| {layout} | {pool} | {row['method']} ({row['mode']}) | {t:.2f} | {100*delta/bt:.2f}% | [{ci[0]:.2f}, {ci[1]:.2f}] | n/a |")
lines+=['','Strong ordinary is selected between ordinary and resident-exact prefetch on validation, not chosen using test latency. PQ/PCA variant, memory allocation, pin fraction and request window are frozen before the new 1024-query test set. Negative savings are retained.','', 'All selected PQ/PCA policies switch between top-k predicted-parent prefetch on a non-ready frontier and ordinary queue8 prefetch when all frontier raw vectors are already resident; they are not pure standalone-only policies. The clairvoyant reference knows future use only among already exposed current queue/frontier neighbor pages, with the same finite banks, buffers, channel credits and total memory budget. It can prefetch before required resident exact work and credit that work later. Its heuristic schedule is achievable but is not proof of a global optimum; the reference also may imitate the strong baseline. Capture is (baseline - predictor)/(baseline - oracle), undefined for a nonpositive denominator; failure to find a better oracle schedule does not establish zero remaining headroom.','', 'Codes and model assets are persistently resident; train-selected raw pinned pages are warm. The dynamic LRU starts cold each query. Startup code/model/pinned-page bytes are reported separately, never silently amortized. Query concurrency is one. Logical HBM capacity is modeled; the measured A6000 uses GDDR6.']
factor_path=R/'remote_factor_controls.json'
factors=json.loads(factor_path.read_text()) if factor_path.exists() else {}
for layout,pp in factors.items():
 for pool,ff in pp.items():
  for name,entry in ff.items():entry.pop('rows',None)
lines+=['', 'Asset audit: calibrated PQ score archives already contain the exact old queue-min scores; 16216 validation queue waves matched exactly and explicit replacement changed no per-query latency. Raw PQ/PCA use consistent surrogate scores. Scheduling limit: the hybrid branch delays known-queue prefetch until scoring finishes. Post-freeze cached-ready and two-phase validation diagnostics do not alter the primary held-out selection. Consequently these results bound the evidence for this implementation, not the possible benefit of every cheap predictor.']
(R/'remote_final_analysis.json').write_text(json.dumps({'host':HOST,'remote_path':str(R),'rows':rows,'factor_controls':factors},indent=2));(R/'REMOTE_RESULTS.md').write_text('\n'.join(lines)+'\n')
try:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
 for ax,layout in zip(axes,['gorder','porder']):
    x=np.arange(3);pools=['8','16','32']
    for label,fam in [('Strong ordinary','strong'),('PQ','pq'),('PCA','pca'),('Two-hop oracle','oracle')]:
        yy=[]
        for pool in pools:
            matches=[z for z in rows if z['layout']==layout and z['pool_mib']==pool]
            if fam=='oracle':value=matches[0]['oracle_us']
            elif fam=='strong':value=next(z['latency_us'] for z in matches if z['family']==z['strong_baseline'])
            else:value=next(z['latency_us'] for z in matches if z['family']==fam)
            yy.append(np.nan if value is None else value)
        ax.plot(x,yy,marker='o',label=label)
    ax.set_xticks(x,pools);ax.set_xlabel('Total incremental memory (MiB)');ax.set_title(layout);ax.grid(alpha=.2)
 axes[0].set_ylabel('Modeled latency with measured GPU costs (us)');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(R/'remote_latency_comparison.png',dpi=180);fig.savefig(R/'remote_latency_comparison.pdf')
except ImportError:(R/'plot_unavailable.txt').write_text('matplotlib unavailable on remote; no local fallback performed')
print('\n'.join(lines))
