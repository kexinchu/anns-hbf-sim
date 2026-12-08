from pathlib import Path
import socket
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'residual_analysis';s=(R/'scenario_simulator.py').read_text()
s=s.replace("    st=Counter(time_us=0.","    pending_candidates=deque();wave_admitted=0\n    retry_enabled=bool(getattr(policy,'retry_enabled',False))\n    st=Counter(time_us=0.")
needle='    def progress():\n'
insert='''    def refill(from_event=False):
        nonlocal wave_admitted
        if not retry_enabled:return
        while pending_candidates and wave_admitted<budget:
            p=pending_candidates[0];b=bank(p)
            if p in required or p in outstanding or p in host or (c.skip_resident_prefetch and p in buffers[b]):
                pending_candidates.popleft();continue
            active=sum(r['prefetch'] for r in outstanding.values())
            if active>=budget:
                st['retry_window_stalls']+=int(from_event);break
            pending_candidates.popleft()
            if enqueue(p,True):
                wave_admitted+=1;st['retry_event_issued']+=int(from_event)
                st['max_retry_wave_admitted']=max(st['max_retry_wave_admitted'],wave_admitted)
                st['max_spec_outstanding']=max(st['max_spec_outstanding'],active+1)
        assert wave_admitted<=budget
    def progress():
'''
assert needle in s;s=s.replace(needle,insert)
s=s.replace('        progress()\n    def advance(duration):','        if kind==1:refill(True)\n        progress()\n    def advance(duration):')
s=s.replace('        current_wave=wi\n','        st[\'retry_abandoned_at_wave_end\']+=len(pending_candidates)\n        pending_candidates.clear();wave_admitted=0\n        current_wave=wi\n')
a=s.index('        issued=0\n        for p in dict.fromkeys(candidates):');b=s.index("        st['max_host_pages']",a)
old=s[a:b];new='''        if retry_enabled:
            # Snapshot existing eligible addresses in unchanged order. At most
            # budget can ever be admitted this wave, so only that prefix is needed.
            eligible=[]
            for p in dict.fromkeys(candidates):
                p=int(p);b=bank(p)
                if p in required or p in outstanding or p in host:continue
                if c.skip_resident_prefetch and p in buffers[b]:continue
                eligible.append(p)
                if len(eligible)>=local_budget:break
            assert len(eligible)<=256, '1024B pending ID reservation exceeded'
            pending_candidates.extend(eligible)
            st['max_pending_ids']=max(st['max_pending_ids'],len(pending_candidates))
            refill(False)
        else:
'''+''.join('    '+line+'\n' for line in old.rstrip().splitlines())
s=s[:a]+new+s[b:]
s=s.replace("    st['time_us']=now", "    st['retry_abandoned_at_query_end']+=len(pending_candidates)\n    pending_candidates.clear()\n    st['time_us']=now")
(D/'retry_simulator.py').write_text(s)
