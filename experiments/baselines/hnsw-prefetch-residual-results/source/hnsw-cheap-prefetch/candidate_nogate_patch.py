from pathlib import Path
p=Path(__file__).resolve().parent/'candidate_twophase_experiment.py';s=p.read_text()
a="                eligible=[i for i in cold_ids if fs[i]<s.get('gate',1.)*reference]"
b="                eligible=list(cold_ids) if s.get('no_gate',False) else [i for i in cold_ids if fs[i]<s.get('gate',1.)*reference]"
assert a in s;p.write_text(s.replace(a,b))
