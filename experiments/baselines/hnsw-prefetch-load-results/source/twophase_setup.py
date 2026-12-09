from pathlib import Path
import socket
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent
s=(R/'scenario_simulator.py').read_text()
needle="        prepared=None\n"
insert='''        preissued=0
        early_pages=set()
        if hasattr(policy,'preissue'):
            for p in dict.fromkeys(policy.preissue(wi,state)):
                if preissued>=budget: break
                p=int(p);b=bank(p)
                if c.skip_resident_prefetch and p in buffers[b]: continue
                if p in required or p in outstanding or p in host: continue
                active=sum(r['prefetch'] for r in outstanding.values())
                if active>=budget: st['prefetch_rejected']+=1;continue
                preissued+=enqueue(p,True);early_pages.add(p)
            st['phase1_issued']+=preissued
            progress()
        prepared=None
'''
assert needle in s;s=s.replace(needle,insert)
s=s.replace('        issued=0\n        for p in dict.fromkeys(candidates):','        issued=preissued\n        for p in dict.fromkeys(candidates):')
s=s.replace('            p=int(p);b=bank(p)\n            if c.skip_resident_prefetch','            p=int(p);b=bank(p)\n            if p in early_pages: continue\n            if c.skip_resident_prefetch')
s=s.replace("        st['max_host_pages']=", "        assert issued<=local_budget\n        st['phase2_issued']+=issued-preissued\n        st['max_prefetch_admitted_per_wave']=max(st['max_prefetch_admitted_per_wave'],issued)\n        st['max_host_pages']=")
(R/'twophase_scenario_simulator.py').write_text(s)
e=(R/'remote_experiment.py').read_text().replace('from scenario_simulator import','from twophase_scenario_simulator import')
needle='    def prepare(self,wi,unused_pages,unused_groups,state):'
insert='''    def preissue(self,wi,state):
        if not self.s.get('two_phase',False) or not self.q['queue'][wi]:return []
        return self.group('predictions',wi,0)
'''+needle
assert needle in e;e=e.replace(needle,insert)
(R/'twophase_remote_experiment.py').write_text(e)
