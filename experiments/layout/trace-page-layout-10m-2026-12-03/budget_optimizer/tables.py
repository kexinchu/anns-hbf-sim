from pathlib import Path
import json
P=Path(__file__).resolve().parent;D=P/'results';o=json.loads((D/'optimization_summary.json').read_text());a=json.loads((D/'analysis.json').read_text());e=json.loads((D/'evaluation.json').read_text())
L=['# Budgeted optimizer — measured tables','','## Budget and coverage','',f'- Stop: `{o["stop"]}`; evaluated {o["evaluated_swaps"]}; accepted {o["accepted_swaps"]}; complete affected-query replays {o["replay_queries"]}.',f'- Candidate occurrences {o["candidate_occurrences"]}; unique swaps {o["unique_candidates"]}.',f'- Evaluated affected union {o["evaluated_affected_unique"]}/100000; accepted affected union {o["accepted_affected_unique"]}/100000.',f'- Final changed training statistics {o["actual_changed_training_queries"]}; changed training page sets {a["training_page_set_changed_queries"]}.',f'- Physical changes: {a["training_change"]["changed_node_positions"]} node positions; {a["training_change"]["changed_physical_pages"]} pages.',f'- Peak optimizer RSS {o["peak_rss_kib"]/1024**2:.2f} GiB; logged page-query incidences {o["base_incidences"]:,}.','','## Training cost','','| Phase | Seconds |','|---|---:|']
for k,v in o['times'].items():L.append(f'| {k} | {v:.3f} |')
L += [f'| total optimizer process | {o["total_seconds"]:.3f} |',f'| independent evaluation process | {e["total_seconds"]:.3f} |','','Counterfactual/routing/update times are components of optimization_seconds, not additional totals. Initial co-expansion layout construction is reused and excluded. Final full100k verification is included in total cost but excluded from the50000 proposal-replay budget.','','## Training results — all100k, fixed L80,width16','','| Metric | Original co-expansion | Optimized | Relative change |','|---|---:|---:|---:|']
for i,k in enumerate(['pages','rounds','scored','extra_scored','expanded','cache_bytes']):
 x=o['base_mean'][i];y=o['final_mean'][i];L.append(f'| {k} | {x:.6f} | {y:.6f} | {(y/x-1)*100:+.6f}% |')
L+=['','All100k ordered answers remain identical.','','## Fresh held-out: calibration-selected actual settings','','| Layout | L | Test recall | Pages | Waves | Scored |','|---|---:|---:|---:|---:|---:|']
for r in a['selected_test']:L.append(f'| {r["layout"]} | {r["L"]} | {r["recall"]*100:.5f}% | {r["pages"]:.4f} | {r["rounds"]:.5f} | {r["scored"]:.4f} |')
L+=['','## Recall .95 interpolation','','Retrospective adjacent-L interpolation, not a directly measured single setting.','','| Layout | Pages | Waves | Scored | L bracket |','|---|---:|---:|---:|---|']
for n,r in a['points'].items():L.append(f'| {n} | {r["pages"]:.4f} | {r["rounds"]:.5f} | {r["scored"]:.4f} | {r["lowL"]}–{r["highL"]} |')
L+=['','| Comparison | Pages relative change [95% CI] | Waves relative change [95% CI] |','|---|---|---|']
for n,r in a['comparisons'].items():
 cells=[]
 for k in ['pages','rounds']:
  x=r[k];lo,hi=x['relative_ci95'];cells.append(f'{100*x["relative_change"]:+.5f}% [{100*lo:+.5f}%, {100*hi:+.5f}%]')
 L.append('| '+n+' | '+' | '.join(cells)+' |')
L+=['','## Same-L new-test changes: optimized vs original co-expansion','','| L | Changed answers | Changed stats | Recall difference pp | Fewer waves | More waves | Mean wave delta |','|---|---:|---:|---:|---:|---:|---:|']
for r in a['sameL_optimized_vs_train']:L.append(f'| {r["L"]} | {r["changed_answers"]} | {r["changed_stats"]} | {100*r["recall_delta"]:+.6f} | {r["queries_fewer_waves"]} | {r["queries_more_waves"]} | {r["mean_stats_delta"][1]:+.6f} |')
L += ['',f'Bootstrap: {a["bootstrap"]}', '',f'Training change breakdown: {a["training_change"]}', '', '![Held-out curves](heldout_curves.png)', '', '![Training coverage](training_coverage.png)']
(P/'RESULT_TABLES.md').write_text('\n'.join(L)+'\n')
