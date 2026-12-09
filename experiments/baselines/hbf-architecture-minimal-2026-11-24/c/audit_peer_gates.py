"""Independent CPU audit of recorded finite-slot artificial visibility gates."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
cases=['test-pq128-r2048-stream-i32-cap1','test-pq256-r32-stream-i128-cap1','test256-r64-cap1']
results=[]
for name in cases:
    matches=[x for x in (a.root/'a').glob('**/'+name) if x.is_dir()];assert len(matches)==1,(name,matches)
    d=matches[0];cfg=json.loads((d/'config.json').read_text());rows=[json.loads(x) for x in (d/'timeline.jsonl').read_text().splitlines()]
    source=cfg['rate_gate_sha256'];available=[x for sub in ['a/gate-source-evidence','c/gate-source-evidence'] for x in (a.root/sub).glob('*.py') if hashlib.sha256(x.read_bytes()).hexdigest()==source];assert available,(name,source)
    n=0;slack=[];rounding=[];max_waiting=0;credit_grant_margin=[];enqueue_margin=[]
    for row in rows:
        strict_end=row['request_origin_ns'];logged_end=strict_end;cum=0;events=[]
        chunks=row['chunks']
        assert sum(x['bytes'] for x in chunks)==row['transferred_bytes']
        for i,c in enumerate(chunks):
            n+=1;assert c['bytes']==c['pages']*4096;cum+=c['bytes'];assert cum==c['visible_cumulative_bytes']
            rate=int(c['visible_rate_cap_bytes_per_second']);assert rate==c['visible_rate_cap_bytes_per_second']
            duration=(c['bytes']*10**9+rate-1)//rate
            strict_end=max(strict_end,c['copy_submit_ns'])+duration
            assert c['virtual_link_ready_ns']==c['copy_submit_ns']
            assert c['virtual_link_begin_ns']==max(logged_end,c['copy_submit_ns'])
            rounding.append(c['virtual_link_end_ns']-c['virtual_link_begin_ns']-duration)
            logged_end=c['virtual_link_end_ns']
            assert c['visible_not_before_ns']==logged_end
            assert row['request_origin_ns']<=c['host_gather_begin_ns']<=c['host_gather_end_ns']<=c['copy_submit_ns']<=c['visible_granted_host_ns']<=c['gather_enqueued_ns']<=row['completed_ns']
            slack.append(c['visible_granted_host_ns']-strict_end);assert slack[-1]>=0
            events.extend([(c['host_gather_begin_ns'],1),(c['visible_granted_host_ns'],-1)])
            if i>=3:
                credit_grant_margin.append(c['host_gather_begin_ns']-chunks[i-3]['visible_granted_host_ns'])
                enqueue_margin.append(c['host_gather_begin_ns']-chunks[i-3]['gather_enqueued_ns'])
                assert credit_grant_margin[-1]>=0
        waiting=0
        for _,delta in sorted(events):waiting+=delta;max_waiting=max(max_waiting,waiting)
        assert waiting==0 and max_waiting<=3
    results.append(dict(case=name,source_sha256=source,matching_archived_source=str(available[0]),windows=len(rows),chunks=n,exact_integer_deadline_pass=True,minimum_observed_grant_slack_ns=min(slack),internal_duration_rounding_ns=[min(rounding),max(rounding)],maximum_chunks_gathered_but_not_visibility_granted=max_waiting,minimum_third_successor_start_after_previous_grant_ns=min(credit_grant_margin) if credit_grant_margin else None,minimum_third_successor_start_after_previous_enqueue_log_ns=min(enqueue_margin) if enqueue_margin else None,scope='Observed timestamps verify exact deadline and necessary finite-slot conditions. GPU-completion credit reuse additionally relies on the archived producer done.synchronize() guard; these logs alone lack GPU completion timestamps. Not HBF hardware service.'))
out=dict(complete=True,results=results)
(a.root/'c/peer_gate_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
