"""Normalize saved measurements; never estimates missing runs or GPU cost.

Run only after the suites and native IVF-PQ supplement are complete.
Outputs per-128-query repetition records and their medians. Graph L3/P3
share actual GPU phases; IVF L3/P3 have separately measured GPU phases.
"""
from pathlib import Path
import json
import statistics as stats

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def normalize(name, family, mode, reps, evidence, notes=""):
    assert reps and all(x['queries'] == 128 for x in reps)
    fields = ('gpu_phase_ms', 'conditional_ms', 'read_completion_path_ms',
              'delivery_bytes', 'sense_bytes', 'recall', 'charged_gpu_peak_bytes')
    for r in reps:
        if r['conditional_ms'] is not None:
            assert abs(r['conditional_ms'] - r['gpu_phase_ms'] - r['read_completion_path_ms']) < 1e-5
        assert r['charged_gpu_peak_bytes'] <= 8 * 1024**3
    medians = {key: stats.median([r[key] for r in reps])
               if all(r[key] is not None for r in reps) else None for key in fields}
    return dict(name=name, family=family, mode=mode, queries=128,
                repetitions=len(reps), records=reps, median=medians,
                max_charged_gpu_peak_bytes=max(r['charged_gpu_peak_bytes'] for r in reps),
                recall_range=[min(r['recall'] for r in reps), max(r['recall'] for r in reps)],
                evidence=str(evidence.relative_to(ROOT)), notes=notes)


def ivf(name, mode, directory, native=False):
    assert read(directory / 'complete.json')['complete']
    rows = read(directory / 'rows.json')
    records = []
    for rep in sorted({r['repeat'] for r in rows}):
        rr = [r for r in rows if r['repeat'] == rep]
        assert len(rr) == 4 and [r['lo'] for r in rr] == [4608, 4640, 4672, 4704]
        gpu = sum(r['gpu_event_envelopes_ms'] for r in rr)
        clock = sum(r['logical_window_ps'] / 1e9 for r in rr)
        if native:
            counters = rr[-1]['model']['counters']
            budget = max(r['logical_memory_peak'] for r in rr)
        else:
            counters = {k: sum(r['model_window_counters'].get(k, 0) for r in rr)
                        for k in ('delivery_bytes', 'sense_bytes')}
            budget = max(r['memory']['logical_including_receiver_and_host_directory'] for r in rr)
        records.append(dict(rep=rep, queries=128, gpu_phase_ms=gpu,
            conditional_ms=clock, read_completion_path_ms=clock-gpu,
            delivery_bytes=counters['delivery_bytes'], sense_bytes=counters.get('sense_bytes', 0),
            recall=stats.mean(r['recall_mean'] for r in rr), charged_gpu_peak_bytes=budget,
            functional_h2d_ms=sum(r['functional_h2d_gpu_event_ms'] for r in rr),
            functional_d2h_ms=sum(r['feedback_transport_gpu_event_ms'] for r in rr),
            harness_ms=sum(r['harness_wall_ms'] for r in rr)))
    assert len(records) == (1 if name == 'C-fixed' else 3)
    return normalize(name, 'IVF', mode, records, directory,
        'Resident native codes' if native else 'Serial reference with real lazy code/centroid caches')


def graph(name, mode, nrep):
    records = []
    for rep in range(nrep):
        directory = ROOT / 'graph/formal-suite-v5' / f'{name}-rep{rep}'
        s = read(directory / 'summary.json')
        assert s['actual_gpu_measurement'] and s['config']['count'] == 128
        assert len(s['windows']) == 4
        gpu = sum(w['gpu_event_ms'] for w in s['windows'])
        clock = s['models'][mode]['now_ps'] / 1e9
        counters = s['models'][mode]['counters']
        records.append(dict(rep=rep, queries=128, gpu_phase_ms=gpu,
            conditional_ms=clock, read_completion_path_ms=clock-gpu,
            delivery_bytes=counters['delivery_bytes'], sense_bytes=counters.get('sense_bytes', 0),
            recall=s['recall_at_10'],
            charged_gpu_peak_bytes=max(w['conservative_peak_budget_bytes']
                                       for w in s['windows'] + s['warmup_metrics']),
            functional_h2d_ms=sum(w['pci_h2d_ms'] for w in s['windows']),
            functional_d2h_ms=sum(w['pci_feedback_d2h_ms'] for w in s['windows']),
            harness_ms=s['host_harness_s']*1000,
            cold_delivery_bytes=s['windows'][0]['actual_union_delivery_bytes'],
            later_windows_delivery_bytes=[w['actual_union_delivery_bytes'] for w in s['windows'][1:]]))
    return normalize(name, 'graph', mode, records, ROOT/'graph/formal-suite-v5',
        'Same measured GPU phases drive paired L3/P3; serial reference, real lazy cache')


def cagra(mode):
    directory = ROOT/'shared/native-formal-v1'/f'{mode}-128'
    records = []
    for r in read(directory/'summary.json'):
        gpu=r['gpu_measured']['search_ms']+r['gpu_measured']['refine_ms']
        clock=r['modeled_seconds']*1000
        counters=r['model']['counters']
        records.append(dict(rep=r['rep'], queries=r['queries'],gpu_phase_ms=gpu,
            conditional_ms=clock,read_completion_path_ms=clock-gpu,
            delivery_bytes=counters['delivery_bytes'],sense_bytes=counters.get('sense_bytes',0),
            recall=r['recall'],charged_gpu_peak_bytes=r['allocation_peak_bytes'],
            functional_copy_ms=r['gpu_measured']['functional_copy_ms'],
            harness_ms=r['harness_wall_seconds']*1000))
    assert len(records) == 3
    return normalize('native-CAGRA','graph',mode,records,directory,
        'Resident compressed graph, full-page raw drain; .967578 recall on larger GPU4096 set held out from tuning; do not retune on 128 slice')


def rabitq():
    directory=ROOT/'shared/rabitq/results/first128'
    records=[]
    for r in read(directory/'summary.json')['results']:
        records.append(dict(rep=r['rep'],queries=r['queries'],gpu_phase_ms=r['gpu_event_ms'],
            conditional_ms=None,read_completion_path_ms=None,delivery_bytes=0,sense_bytes=0,
            recall=r['recall'],charged_gpu_peak_bytes=r['charged_gpu_peak_bytes'],
            harness_ms=r['host_wall_ms']))
    assert len(records) == 3
    return normalize('native-9bit-RaBitQ','IVF','no-external-read',records,directory,
        'Resident index, no external reads or HBF model; GPU clock excludes functional query/result transport')


def main():
    rows=[]
    for mode in ('L3','P3'):
        for name in ('A','B','C','C-fixed'):
            rows.append(ivf(name,mode,ROOT/'ivf/formal-main-v1'/f'{name}-{mode}'))
        for name in ('A','B','C','Cw16','Acentroid'):
            rows.append(graph(name,mode,3 if name in ('A','B','C') else 1))
        rows.append(cagra(mode))
        rows.append(ivf('native-IVF-PQ',mode,ROOT/'ivf/native-formal-v1'/mode,True))
    rows.append(rabitq())
    result=dict(scope='A6000-compute-driven conditional HBF, LAION10M, ready32, 8GiB, queries4608:4736',
        aggregation='median of complete 128-query repetitions; components have individual medians',
        recall_policy='common .96 feasibility floor, not exactly equal realized recall; larger holdout quality reported separately',
        clocks='Real GPU phase envelopes; uncalibrated conditional model; no physical GPU+HBF throughput claim',
        rows=rows)
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Wrote {len(rows)} completed conditions to {ROOT / "comparison.json"}')


if __name__ == '__main__':
    main()
