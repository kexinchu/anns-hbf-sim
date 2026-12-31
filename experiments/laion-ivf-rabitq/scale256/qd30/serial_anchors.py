"""Two-seed B4 live serial anchors, separate from the shared trace sweep."""
import json
import os
import time
from pathlib import Path

import numpy as np

from direct_serial import SEEDS, SECONDS, FixturePages, OUT, Spill, open_model, summarize

DEST=Path('build/qd30/serial-anchors.json')
B=4
CORES=os.sched_getaffinity(0)


def processes():
    pool={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            raw=(proc/'stat').read_text()
            fields=raw[raw.rfind(')')+2:].split()
            key=(int(proc.name),int(fields[19]))
            pool[key]=(raw[raw.find('(')+1:raw.rfind(')')],int(fields[11])+int(fields[12]))
        except (FileNotFoundError,PermissionError,IndexError,ProcessLookupError):
            pass
    return pool


def heavy_task_active():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args=(proc/'cmdline').read_bytes().split(b'\0')
            if 'python' in Path(os.fsdecode(args[0])).name and any(
                a.endswith((b'/stronghbf/fine.py',b'/stronghbf/paired.py')) for a in args[1:]):
                return True
        except (FileNotFoundError,PermissionError,IndexError,ProcessLookupError):
            pass
    return False


def counters():
    cpu={}
    for row in Path('/proc/stat').read_text().splitlines():
        name,*values=row.split()
        if name.startswith('cpu'):
            fields=np.asarray(values[:8],dtype='i8')
            cpu[name]=np.array([fields.sum(),fields[3]+fields[4]])
    cpu['selected']=sum(cpu['cpu'+str(i)] for i in CORES)
    freq=[int(Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq').read_text())/1000 for i in sorted(CORES)]
    temp={}
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        name=(zone/'type').read_text().strip()
        if name in ('x86_pkg_temp','TCPU_PCI'):
            temp[name]=float((zone/'temp').read_text())/1000
    return time.monotonic(),cpu,processes(),dict(frequency_MHz=freq,temperature_C=temp,load1=os.getloadavg()[0])


def state(start,end):
    wall=end[0]-start[0]
    totals={}
    for name in ('cpu','selected'):
        ticks,idle=end[1][name]-start[1][name]
        totals[name]=1-idle/ticks
    ticks=os.sysconf('SC_CLK_TCK')
    users=sorted(((y[1]-start[2].get(k,(y[0],0))[1],str(k[0]),y[0]) for k,y in end[2].items()),reverse=True)
    return dict(wall_s=wall,busy_fraction=totals,start=start[3],end=end[3],
                top_tasks=[dict(pid=int(pid),name=name,percent=100*t/ticks/wall) for t,pid,name in users[:6]])


def live(ep, qd, model, rate, seed, expected):
    ep.hbf=model
    model.reset(True)
    ep.request(128,B,'hbf-256')
    rng=np.random.default_rng(seed)
    count=round(rate*SECONDS/B)
    stamps=rng.exponential(1000/rate,(count,B)).cumsum().reshape(count,B)
    positions=256+B*rng.integers(0,1024//B,count)
    values=np.empty((count,3))
    before=counters()
    for i,start in enumerate(positions):
        ms,ids,n,io=ep.request(start,B,'hbf-256')
        assert np.array_equal(ids,expected[start-256:start-256+B])
        values[i]=ms,io,(n+ep.code_pages)*4096
    after=counters()
    while_heavy=heavy_task_active()
    assert not while_heavy, 'A parallel fine/paired sweep overlapped the live anchor'
    result=summarize(stamps,*values.T,B,rate)
    return dict(b=B,qd=qd,rate=rate,seed=seed,**result,cpu=state(before,after))


def main():
    print('affinity', sorted(CORES),flush=True)
    ep=Spill(30)
    ep.mode='hbf-256';ep.k=512;ep.freeze_short(480)
    ep.params={'fixed': (480,256)}
    short=np.load(OUT/'30m.p480.k512.short.npy')
    with np.load(OUT/'30m.p480.k512.final.npz') as data:
        final=data['ids']
    ep.ext=FixturePages(ep.ext,np.unique(short[short>=ep.hot_rows]//8))
    ep.raw=FixturePages(ep.raw,np.unique(final//4))
    expected=np.load(OUT/'30m.strict.answers.npy')
    models={qd:open_model(qd) for qd in (8,256)}
    prior=json.loads(Path('build/qd30/serial-live.json').read_text())
    base={qd:{520:all(x['passed'] for x in prior['rows'] if x['b']==B and x['qd']==qd)} for qd in models}
    result=dict(b=B,seconds=SECONDS,seeds=SEEDS,affinity=sorted(CORES),rows=[],pairs=[],
                previous_520=[r for r in prior['rows'] if r['b']==B],
                clock='real end-to-end GPU+software and simulated HBF/arrival clocks, serial FCFS',
                state='fine and paired CPU sweeps finish before warmup and measurement')
    if heavy_task_active():print('fixture ready; waiting for project CPU sweep',flush=True)
    while heavy_task_active():time.sleep(2)
    for start in range(256,1280,B):
        ep.request(start,B,'hbf-256')
    print('warmup complete',flush=True)
    def persist():
        ep.memory();result['peak_gib']=ep.peak/2**30
        temp=DEST.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(DEST)
    def probe(points):
        for seed,order in ((SEEDS[0], points), (SEEDS[1],list(reversed(points)))):
            for qd,rate in order:
                row=live(ep,qd,models[qd],rate,seed,expected)
                result['rows'].append(row)
                persist()
                print('live',qd,rate,seed,round(row['lat_ms'],3),row['passed'],round(row['service_ms'],3),flush=True)
        for qd,rate in points:
            pair=[r for r in result['rows'] if r['qd']==qd and r['rate']==rate]
            base[qd][rate]=all(r['passed'] for r in pair)
            result['pairs'].append(dict(qd=qd,rate=rate,passed=base[qd][rate],
                    completed_qps=np.mean([r['completed_qps'] for r in pair]),
                    mean_ms=np.mean([r['lat_ms'] for r in pair])))
        persist()
    probe([(8,500),(256,600)])
    targets=[]
    if not base[8][500]:targets.append((8,480))
    targets.append((256,650 if base[256][600] else 550))
    probe(targets)
    targets=[]
    if not any(base[8].values()):targets.append((8,550))
    if base[256].get(650):targets.append((256,700))
    if targets:probe(targets)
    if base[8].get(550):probe([(8,580)])
    result['tested']={q:{r:v for r,v in a.items()} for q,a in base.items()}
    persist()

if __name__=='__main__':main()
