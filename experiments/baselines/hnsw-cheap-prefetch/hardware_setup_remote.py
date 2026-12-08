from pathlib import Path
import socket
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'residual_analysis';D.mkdir(exist_ok=True)
s=(R/'scenario_simulator.py').read_text()
s=s.replace('    slots: int = 2','    slots: int = 2\n    parallel_bank_sense: bool = False')
s=s.replace('    sensing=set(); transferring=set();','    sensing=Counter(); transferring=set();')
s=s.replace("elif b not in sensing:","elif c.parallel_bank_sense or b not in sensing:")
s=s.replace('sensing.add(b)','sensing[b]+=1')
s=s.replace("            sensing.remove(b);r['state']='ready';", "            sensing[b]-=1\n            if sensing[b]==0:del sensing[b]\n            r['state']='ready';")
(D/'hardware_simulator.py').write_text(s)
