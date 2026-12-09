"""Audit raw live-search outputs and aggregate measured/model-clock results."""
import csv
import copy
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent


def read(name):
    return [json.loads(x) for x in (P / name).read_text().splitlines()]


def audit_ledger(path, rows=None, frame_limit=8192):
    if rows is None:
        rows = [json.loads(x) for x in path.read_text().splitlines()]
    states, seen = {}, set()
    inflight = frames = peak_reads = peak_frames = 0
    now = 0
    gpu_end = 0
    batch_start = None
    overlap = 0
    wave = 0
    merged = 0
    batches = 0
    last_time = 0
    for r in rows:
        t, typ, pid, rid = r['t_ps'], r['event'], r['page'], r['id']
        assert t >= now, 'event order'
        overlap += max(0, min(t, gpu_end) - now) if inflight else 0
        now = t
        if typ == 'wave_known':
            assert frames == 0 and inflight == 0 and t >= gpu_end and merged == wave, 'early next wave'
            wave += 1
        elif typ == 'read_issue':
            assert pid not in seen and rid not in states, 'duplicate read'
            seen.add(pid)
            states[rid] = [pid, 'issued']
            inflight += 1
            frames += 1
            peak_reads = max(peak_reads, inflight)
            peak_frames = max(peak_frames, frames)
            assert frames <= frame_limit, 'frame overflow'
        elif typ == 'read_done':
            assert states[rid] == [pid, 'issued'], 'bad HBF completion'
            states[rid][1] = 'read'
            inflight -= 1
        elif typ == 'frame_ready':
            assert states[rid] == [pid, 'read'], 'bad HBM visibility'
            states[rid][1] = 'ready'
        elif typ == 'score_start':
            assert states[rid] == [pid, 'ready'], 'score before visibility'
            states[rid][1] = 'scoring'
            if batch_start != t:
                assert t >= gpu_end, 'overlapping GPU batches'
                batches += 1
                gpu_end = t + r['value']
                batch_start = t
        elif typ == 'score_done':
            assert states[rid] == [pid, 'scoring'] and t == gpu_end, 'bad score completion'
            states[rid][1] = 'done'
            frames -= 1
        elif typ == 'merge_start':
            assert frames == 0 and inflight == 0 and t >= gpu_end and merged == wave-1, 'early merge'
            gpu_end = t + r['value']
        elif typ == 'merge_done':
            assert t == gpu_end and merged == wave-1, 'bad merge completion'
            merged += 1
        elif typ == 'control_start':
            assert merged == wave, 'control before merge'
            assert frames == 0 and t >= gpu_end, 'control before wave finish'
            gpu_end = t + r['value']
        elif typ == 'control_done':
            assert t == gpu_end, 'bad control completion'
        elif typ == 'query_done':
            assert not frames and not inflight and r['value'] == len(seen), 'unfinished query'
            last_time = t
        else:
            raise AssertionError(typ)
    assert last_time and all(s[1] == 'done' for s in states.values())
    assert peak_reads > 5 and merged == wave, 'concurrency/merge count wrong'
    return dict(file=path.name, pages=len(seen), rounds=wave,
                peak_inflight_pages=peak_reads, peak_frames=peak_frames,
                overlap_ps=overlap, latency_ps=last_time, merge_calls=merged, score_batches=batches)


old_dir=Path('/dev/shm/hbf-simulator-v9-20261204')
if not old_dir.exists():old_dir=P.parent/'simulator-v9'
old_native=[json.loads(l) for l in (old_dir/'native_all.jsonl').open()]
old_sim=[json.loads(l) for l in (old_dir/'primary.jsonl').open()]
old_profile={(r['query'],r['k']):r for r in old_native if r['rep']==0}
old_lookup={(r['query'],r['k']):r for r in old_sim}
native=read('native_all.jsonl');sim=read('primary.jsonl')
profile={(r['query'],r['k']):r for r in native if r['rep']==0}
lookup={(r['query'],r['k']):r for r in sim}
expected={(q,k) for q in list(range(80,88))+list(range(112,144)) for k in range(5)}
assert len(native)==600 and len(sim)==200 and set(lookup)==set(profile)==expected
fields=['ids','recall','pages','demand_pages','rounds']
for r in native+sim:
 ref=old_profile[r['query'],r['k']]
 assert all(r[f]==ref[f] for f in fields),(r['query'],r['k'],'changed search')
 if 'waves' in r and r['rep']==0:
  assert all(sorted(a)==sorted(b) for a,b in zip(r['waves'],ref['waves']))
for r in sim:
 assert r['merge_calls']==r['rounds'] and r['score_batches']>=r['merge_calls']
 assert r['peak_inflight_pages']<=r['peak_frames']<=r['frames']
 assert 0<=r['overlap_ps']<=min(r['GPU_busy_ps'],r['HBF_outstanding_ps'])
 assert r['GPU_busy_ps']<=r['latency_ps'] and r['HBF_outstanding_ps']<=r['latency_ps']
 assert r['score_ps']+r['merge_ps']+r['score_batch_overhead_ps']+r['control_ps']==r['GPU_busy_ps']
first=lookup[80,0];ledger_path=P/'hbxim-ledger-q80-k0-r0.jsonl'
ledger=audit_ledger(ledger_path,frame_limit=first['frames'])
for f in ['pages','rounds','peak_inflight_pages','peak_frames','overlap_ps','latency_ps','merge_calls','score_batches']:
 assert ledger[f]==first[f],('ledger output mismatch',f)
bad_checks=[]
for kind in ['duplicate_read','score_before_visibility','merge_before_scores']:
 bad=read(ledger_path.name)
 if kind=='duplicate_read':
  i=next(i for i,r in enumerate(bad) if r['event']=='read_issue');bad.insert(i+1,copy.deepcopy(bad[i]))
 else:
  i=next(i for i,r in enumerate(bad) if r['event']=='frame_ready')
  bad[i]['event']='score_start' if kind=='score_before_visibility' else 'merge_start';bad[i]['value']=1
 try:audit_ledger(ledger_path,bad,first['frames'])
 except AssertionError:bad_checks.append(kind)
 else:raise AssertionError('corrupt ledger accepted')
summary=[]
for k in range(5):
 rs=[r for r in sim if r['k']==k];ors=[r for r in old_sim if r['k']==k]
 ns=[r for r in native if r['k']==k and r['rep']>0]
 r=dict(k=k,queries=40,recall=st.mean(x['recall'] for x in rs),pages=st.mean(x['pages'] for x in rs),
        rounds=st.mean(x['rounds'] for x in rs),merge_calls=st.mean(x['merge_calls'] for x in rs),
        score_batches=st.mean(x['score_batches'] for x in rs),native_ms=st.mean(x['wall_us'] for x in ns)/1000,
        old_merge_calls=st.mean(sum((len(w)+1023)//1024 for w in old_profile[x['query'],k]['waves']) for x in rs),
        old_latency_ms=st.mean(x['latency_ps'] for x in ors)/1e9,old_merge_ms=st.mean(x['merge_ps'] for x in ors)/1e9,
        measured_read_phase_payload_GBs=sum(x['pages']*4096 for x in rs)*1000/sum(x['HBF_outstanding_ps'] for x in rs),
        average_HBIO_busy_sum_us=st.mean(x['HBF_hbio_data_busy_ns'] for x in rs)/1000,
        HBF_queue_waited_pages=st.mean(x['HBF_queue_waited_pages'] for x in rs),
        faster_than_same_k_v9=sum(x['latency_ps']<old_lookup[x['query'],k]['latency_ps'] for x in rs),
        faster_than_new_k0=sum(x['latency_ps']<lookup[x['query'],0]['latency_ps'] for x in rs),
        simulator_execution_s=st.mean(x['simulator_wall_s'] for x in rs))
 for f in ['latency','score','merge','score_batch_overhead','control','HBF_outstanding','GPU_busy','overlap']:
  r[f+'_ms']=st.mean(x[f+'_ps'] for x in rs)/1e9
 assert r['recall']>=.95
 summary.append(r)
controls=[]
for mode in ['matched-window','no-overlap','deferred-single']:
 for k in [0,4]:
  rows=read(mode+'/control%d.jsonl'%k);assert len(rows)==8
  for r in rows:
   assert all(r[f]==profile[r['query'],k][f] for f in fields)
   assert r['merge_calls']==r['rounds']
   if mode=='no-overlap':assert r['overlap_ps']==0
  trace=audit_ledger(P/mode/('hbxim-ledger-q112-k%d-r0.jsonl'%k),frame_limit=rows[0]['frames'])
  for f in ['latency_ps','overlap_ps','pages','merge_calls']:assert trace[f]==rows[0][f]
  controls.append(dict(mode=mode,k=k,queries=8,latency_ms=st.mean(r['latency_ps'] for r in rows)/1e9,
       merge_ms=st.mean(r['merge_ps'] for r in rows)/1e9,score_ms=st.mean(r['score_ps'] for r in rows)/1e9,
       primary_subset_ms=st.mean(lookup[r['query'],k]['latency_ps'] for r in rows)/1e9,
       old_subset_ms=st.mean(old_lookup[r['query'],k]['latency_ps'] for r in rows)/1e9,
       old_subset_merge_ms=st.mean(old_lookup[r['query'],k]['merge_ps'] for r in rows)/1e9))
guards=read('guard.jsonl')
for d in ['matched-window','no-overlap','deferred-single']:guards+=read(d+'/guard.jsonl')
assert all(not r['foreign'] for r in guards)
audit=dict(main_cases=200,controls=48,all_paths_and_answers_equal_v9=True,ledger=ledger,
 negative_checks_rejected=bad_checks,GPU_guard_samples=len(guards),foreign_GPU_processes=False,
 control_results=controls)
(P/'summary.json').write_text(json.dumps(summary,indent=2));(P/'audit.json').write_text(json.dumps(audit,indent=2))
with (P/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print(json.dumps(dict(summary=summary,audit=audit),indent=2))


