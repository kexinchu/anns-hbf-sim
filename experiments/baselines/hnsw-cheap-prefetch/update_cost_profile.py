"""Freeze local CPU costs from validation only; never GPU latency claims."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
x=json.loads((R/'native_benchmark_validation.json').read_text());w=x['wave_count']/x['query_count']
o={'status':'validation measured; all existing model timings included','scope':'local arm64 native single-thread CPU measurements, not GPU/HBM; cachepollution64MiB outside timed queries','measurement_selection':'warm per-wave medians-of3 averaged over validation; uninstrumented per-query medians-of5; effective stage cost=max(instrumented mean,(uninstrumented query mean-prep mean)/meanwaves) to avoid timer-instrumentation/aggregation undercharging','models':{}}
for m,z in x['models'].items():
 prep=z['warm_median_of3']['prep_us']['mean'];stage=z['warm_median_of3']['stage_score_select_us']['mean'];q=z['uninstrumented_query_us']['mean']
 cp=z['cache_polluted']['prep_us']['mean'];cs=z['cache_polluted']['stage_score_select_us']['mean'];cq=z['cold_uninstrumented_query_us']['mean']
 o['models'][m]={'prep_us':prep,'score_select_us_perwave':max(stage,(q-prep)/w),'raw_instrumented_score_select_us_perwave':stage,'uninstrumented_scoring_us_perquery':q,'cold_prep_us':cp,'cold_score_select_us_perwave':max(cs,(cq-cp)/w),'raw_cold_score_select_us_perwave':cs,'cold_uninstrumented_scoring_us_perquery':cq}
o['graph_us_by_parent_count']={k:z['warm_us']['mean'] for k,z in x['ordinary_graph_control'].items()};o['cold_graph_us_by_parent_count']={k:z['cache_polluted_us']['mean'] for k,z in x['ordinary_graph_control'].items()}
e=R/'native_exact_validation.json'
if e.exists():
 e=json.loads(e.read_text());o['exact_cache']={'warm_intercept_us':e['warm_linear_intercept_pervector_us'][0],'warm_per_vector_us':e['warm_linear_intercept_pervector_us'][1],'cold_intercept_us':e['cold_linear_intercept_pervector_us'][0],'cold_per_vector_us':e['cold_linear_intercept_pervector_us'][1],'warm_by_count_us':{k:v['warm_median_us'] for k,v in e['by_count'].items()},'cold_by_count_us':{k:v['cold_median_us'] for k,v in e['by_count'].items()},'scope':'OLS per-count median CPU costs, rawgather128D+merge/top4; runtime mustgate actualresidentIDs; notGPU'}
(R/'cost_profile.json').write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
