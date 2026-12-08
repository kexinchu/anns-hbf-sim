from pathlib import Path
r=Path(__file__).resolve().parent
s=(r/'twophase_remote_experiment.py').read_text()
old="        return self.group('predictions',wi,0)"
new="        groups=[self.group('predictions',wi,i) for i in range(min(len(self.q['queue'][wi]),self.s.get('pre_queue_k',1)))]\n        return list(dict.fromkeys(p for g in groups for p in g))"
assert old in s
(r/'candidate_twophase_experiment.py').write_text(s.replace(old,new))
p=r/'candidate_twophase_tuning.py';s=p.read_text().replace('from twophase_remote_experiment import','from candidate_twophase_experiment import').replace("PFX='candidate_twophase'","PFX='candidate_measured'").replace("src=R/'gpu_cost_profile_optimized_frozen.json'","src=R/'gpu_candidate_gate_profile.json'")
p=r/'candidate_measured_tuning.py';p.write_text(s)
