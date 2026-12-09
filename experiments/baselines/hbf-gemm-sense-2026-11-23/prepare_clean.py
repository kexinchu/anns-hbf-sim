import socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
s=(P/'benchmark.py').read_text().split('# Actual route-derived')[0]
s=s.replace('P=Path(__file__).resolve().parent;BASE=P.parent',"ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;P=ROOT/'clean_gpu';P.mkdir(exist_ok=False)")
s=s.replace("(P/'protocol.json').write_text", "manifest['pid']=os.getpid()\n(P/'protocol.json').write_text")
s=s.replace('stop.wait(2)','stop.wait(.5)')
s=s.replace("    ans,r=m.run_cut", "    absolute_start=time.time()\n    ans,r=m.run_cut")
s=s.replace('r.update(rep=rep,B=B,', 'r.update(absolute_start=absolute_start,absolute_end=time.time(),rep=rep,B=B,')
s+='''
stop.set();thread.join();(P/'gpu_monitor.json').write_text(json.dumps(monitor))
own=str(os.getpid());entries=[(x['time'],line.split(',')) for x in monitor for line in x['output'].strip().splitlines() if ',' in line]
uuids={z[0].strip() for t,z in entries if z[1].strip()==own};assert len(uuids)==1
foreign=[(t,z) for t,z in entries if z[0].strip() in uuids and z[1].strip()!=own]
(P/'monitor_audit.json').write_text(json.dumps(dict(own_pid=own,foreign=foreign,passed=not foreign),indent=2));assert not foreign,foreign
(P/'complete.json').write_text(json.dumps(dict(complete=True,rows=len(rows),clean_monitor=True)))
print('CLEAN GPU COMPLETE',flush=True)
'''
(P/'clean_gpu_run.py').write_text(s)
# Bound suspect copy batches with ±3s guard around observed foreign intervals.
m=json.loads((P/'gpu_monitor.json').read_text());own='4118554';foreign={}
for x in m:
 for line in x['output'].strip().splitlines():
  z=[v.strip() for v in line.split(',')]
  if len(z)>1 and z[0]=='GPU-474505f8-4b3d-0ba7-65de-8014425baee0' and z[1]!=own:foreign.setdefault(z[1],[]).append(x['time'])
windows=[(min(v)-3,max(v)+3) for v in foreign.values()]
files=sorted((P/'traces').glob('plan_B*.json'),key=lambda f:f.stat().st_mtime);begin=(P/'gpu_rows.json').stat().st_mtime;bad=[]
for f in files:
 end=f.stat().st_mtime
 if any(begin<=b and end>=a for a,b in windows):bad.append(f.name)
 begin=end
(P/'copy_repair_scope.json').write_text(json.dumps(dict(files=bad,foreign_windows=windows,reason='Same target GPU foreign contexts observed; timings intersecting ±3s guards invalidated. Preserve raw original records; actual pages and answers unaffected.'),indent=2));print('copy repairs',bad)
