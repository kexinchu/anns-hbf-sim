"""Aggregate verified records; never substitutes a prototype envelope for GPU work."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def stats(values):
    return dict(median=float(np.median(values)),minimum=float(min(values)),maximum=float(max(values)))

def main():
    p=argparse.ArgumentParser();p.add_argument('analysis',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    data=json.loads(a.analysis.read_text());root=a.analysis.parent;families={};checks=[]
    for row in data['runs']:
        name=Path(row['path']).name;family=name.split('-rep')[0]
        families.setdefault(family,[]).append(row)
        if family in ('B','C','Cw16'):
            ref=root.parent/'cpu_checks'/f'{family}-eval4096'
            if (ref/'answers.npy').exists():
                ref_cfg=json.loads((ref/'summary.json').read_text())['config']
                lo=row['config']['offset']-ref_cfg['offset']
                cpu=np.load(ref/'answers.npy')[lo:lo+row['config']['count']]
                gpu=np.load(root/name/'answers.npy')
                checks.append(dict(run=name,CPU_reference=str(ref),ordered_top10_equal=bool(np.array_equal(cpu,gpu)),
                    mismatched_top10_sets=int(sum(set(x)!=set(y) for x,y in zip(cpu,gpu)))))
    summary={}
    for family,rows in families.items():
        summary[family]=dict(repetitions=len(rows),recall=stats([r['recall_at_10'] for r in rows]),
            GPU_phase_envelope_ms=stats([r['gpu_event_envelope_ms'] for r in rows]),
            peak_RMM_bytes=stats([r['peak_RMM_bytes'] for r in rows]),all_memory_pass=all(r['memory_pass'] for r in rows),
            physical_delivery_bytes=stats([r['actual_union_delivery_bytes'] for r in rows]),
            requested_payload_before_cache_union_bytes=stats([r['logical_requested_payload_bytes_before_cache_and_union'] for r in rows]),
            P3_sense_bytes=stats([r['models']['P3']['counters']['sense_bytes'] for r in rows]),
            L3_read_path_ms=stats([r['models']['L3']['modeled_read_path_ms'] for r in rows]),
            P3_read_path_ms=stats([r['models']['P3']['modeled_read_path_ms'] for r in rows]),
            P3_conditional_total_ms=stats([r['models']['P3']['conditional_total_ms'] for r in rows]),
            functional_H2D_ms=stats([r['functional_PCIe_H2D_ms'] for r in rows]),
            functional_D2H_ms=stats([r['functional_PCIe_feedback_D2H_ms'] for r in rows]),
            repeat_answer_hashes=sorted(set(r['answers_sha256'] for r in rows)),
            first_rep_window_cache_state=rows[0]['per_window'],
            first_rep_phase_envelopes_ms=rows[0]['phase_event_envelopes_ms'])
    quality={}
    for family in ('B','C','Cw16'):
        f=root.parent/'cpu_checks'/f'{family}-eval4096'/'summary.json'
        if f.exists():
            q=json.loads(f.read_text())
            quality[family]={k:v for k,v in q.items() if k!='metrics'}
            quality[family]['artifact_path']=str(f)
            quality[family]['artifact_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    profiles={};profile_controls={}
    for f in root.glob('*-profile-analysis.json'):
        profiles[f.stem]=json.loads(f.read_text())
        name=f.name.removesuffix('-profile-analysis.json');pp=root/(name+'-profile');up=root/(name+'-rep0')
        if (pp/'summary.json').exists() and (up/'summary.json').exists():
            ps=json.loads((pp/'summary.json').read_text());us=json.loads((up/'summary.json').read_text())
            pm=ps['windows'][0]['gpu_event_ms'];um=us['windows'][0]['gpu_event_ms']
            profile_controls[name]=dict(profile_GPU_event_ms=pm,unprofiled_same_first32_GPU_event_ms=um,
                profile_to_unprofiled_event_ratio=pm/um,
                ordered_top10_equal=bool(np.array_equal(np.load(pp/'answers.npy'),np.load(up/'answers.npy')[:32])),
                scope='same first32 cold-window output/event-envelope diagnostic; profiler NVTX wall ranges are a separate clock')
    event_audits={}
    for f in root.glob('*-trace32/event-lifecycle-audit.json'):event_audits[f.parent.name]=json.loads(f.read_text())
    paired={}
    if (root/'Acentroid-rep0/routes.npy').exists() and (root/'A-rep0/routes.npy').exists():
        ar=np.load(root/'A-rep0/routes.npy');br=np.load(root/'Acentroid-rep0/routes.npy')
        ai=np.load(root/'A-rep0/answers.npy');bi=np.load(root/'Acentroid-rep0/answers.npy')
        paired['A_graph_route_vs_exact_centroid']=dict(queries=len(ai),ordered_final_ids_equal=bool(np.array_equal(ai,bi)),
            mean_probe_set_overlap=float(np.mean([len(set(x)&set(y))/len(x) for x,y in zip(ar,br)])))
    def read_if(f):return json.loads(f.read_text()) if f.exists() else None
    jobs=read_if(root/'jobs.json') or []
    numerical=read_if(root/'direct-FP64-output-audit.json')
    isolation=read_if(root.parent/'formal-isolation-v5/completion.json')
    a_audit=read_if(root/'A-rep0/independent-output-audit.json')
    complete=(len(jobs)==18 and all(j['returncode']==0 for j in jobs) and len(data['runs'])==11 and
        len(profiles)==4 and len(profile_controls)==4 and all(v['ordered_top10_equal'] for v in profile_controls.values()) and
        len(event_audits)==3 and all(v['passed'] for ea in event_audits.values() for v in ea['models'].values()) and
        len(checks)==7 and all(c['ordered_top10_equal'] for c in checks) and
        numerical is not None and len(numerical['runs'])==18 and all(r['direct_FP64_distances_pass'] for r in numerical['runs']) and
        isolation is not None and isolation['returncode']==0 and isolation['after']=='' and
        a_audit is not None and all(r['CPU_same_actual_route_ordered_top10_equal'] for r in a_audit['A_fixed_route_CPU_checks']) and
        all(v['all_memory_pass'] for v in summary.values()))
    if a.require_complete:assert complete,'final completion/audit gate is not yet satisfied'
    output=dict(completion_gate_passed=complete,completed_jobs=jobs,isolation_completion=isolation,
        direct_FP64_output_audit=numerical,A_actual_route_CPU_audit=a_audit,
        families=summary,CPU_GPU_quality_checks=checks,CPU4096_quality_only=quality,paired_controls=paired,
        profiles=profiles,profile_controls=profile_controls,independent_event_audits=event_audits,analysis_sha256=hashlib.sha256(a.analysis.read_bytes()).hexdigest(),
        bounds=['Actual LAION10M data; 128 evaluation queries; batch 32; 8GiB; frozen configs.',
        'A is graph-routed region scan, not original graph traversal; B/C preserve graph exits but may reorder candidates.',
        'GPU phase envelopes include Python/library control gaps; kernel-active time requires Nsight and is not an overlap oracle.',
        'L3/P3 are uncalibrated conditional serial-window HBF models. No real HBF throughput measured.',
        'GPU payload cache is ordinary lazy code/adj caching, with per-barrier exact sharing; raw cross-window and full-page drain cache unexhausted.',
        '8GiB supports resident compressed native CAGRA; these offload organizations are not necessary at this budget.',
        'CPU4096 quality cannot substitute GPU4096 timing; A has GPU512 tune and GPU128 evaluation only.'])
    a.out.write_text(json.dumps(output,indent=2));print(json.dumps(dict(families=list(summary),output=str(a.out))))

if __name__=='__main__':main()
