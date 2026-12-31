"""Pack small T145 records or verify them with only the Python standard library."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
from zipfile import ZipFile, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
BASE=Path('experiments/E040_sg3-sustain')
TARGET=BASE/'results'
CASES=('gpu-001','gpu-002','gpu-pressure-001',*(f'gpu-trace-{i:03}' for i in range(1,5)))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def pack():
    ROOT=HERE.parents[2]
    members=[TARGET/'refresh-001/run.json',BASE/'gpu/receipts.py']
    for case in CASES:
        run=TARGET/case
        members.append(run/'run.json')
        for f in (ROOT/run/'raw').rglob('*'):
            if f.is_file() and f.name!='test':members.append(f.relative_to(ROOT))
    out=io.BytesIO()
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for path in sorted(members):z.writestr(str(path),(ROOT/path).read_bytes())
    return out.getvalue()

def check(data):
    with ZipFile(io.BytesIO(data)) as z:
        def read(path):return z.read(str(path))
        def document(path):return json.loads(read(path))
        def rows(path):return list(csv.DictReader(io.StringIO(read(path).decode())))
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        body=read(BASE/'gpu/receipts.py')
        assert digest(body)==digest(Path(__file__).read_bytes())
        source=document(TARGET/'refresh-001/run.json')
        assert source['status']=='completed'
        for rid in CASES:
            m=document(TARGET/rid/'run.json')
            assert m['status']=='completed' and m['run_id']==rid and m['exit_code']==0
            for path,h in m['raw_sha256'].items():
                if Path(path).name!='test':assert digest(read(path))==h,path
        assert digest(read(TARGET/'gpu-002/run.json'))==source['dataset']['gpu_manifest']
        raw=TARGET/'gpu-002/raw'
        table=rows(raw/'timing.csv')
        d={(int(r['rep']),int(r['epoch']),int(r['trial']),int(r['dynamic'])):r for r in table
           if r['host']==r['payload']=='0' and int(r['trial'])>=0}
        assert len(d)==640
        costs=rows(raw/'cost.csv')
        assert len(costs)==64
        for ix,bill in enumerate(costs):
            rep,epoch=divmod(ix,32);epoch+=1
            assert int(bill['rep'])==rep and int(bill['epoch'])==epoch
            for col,label in [('sq_ns','publish'),('cq_ns','cq')]:
                delta=[int(d[rep,epoch,t,1][col])-int(d[rep,epoch,t,0][col]) for t in range(5)]
                assert int(bill[label+'_extra_ns'])==max(0,statistics.median(delta))
        pressure=TARGET/'gpu-pressure-001/raw'
        measurements=rows(pressure/'pressure.csv')
        summary=document(pressure/'summary.json')
        assert digest(read(pressure/'group-keys.npy'))==summary['keys']
        for mode,stats in summary['modes'].items():
            for col,m in stats.items():
                values=[float(r[col]) for r in measurements if r['mode']==mode and int(r['trial'])>=0]
                assert len(values)==6 and statistics.median(values)==m['median']
        total=reads=migrated=0
        for ix,mode in enumerate(('batch8','slice8','slice1','auto8'),1):
            info=document(TARGET/f'gpu-trace-{ix:03}/raw/trace.json')
            assert info['trigger_sha']==digest(read(raw/'triggers.csv'))
            assert info['corrupt_byte_check']==[2048,2047,0,1]
            assert len(info['cases'])==2
            for rep,r in enumerate(info['cases']):
                assert r['case']==f'{mode}-r{rep}'
                assert len(r['inputs'])==9 and r['inputs'].items()<=source['raw_sha256'].items()
                assert r['published']==r['acks']==11559448 and r['errors']==r['refs_left']==0
                assert r['committed']==r['reclaimed']==r['erased']==10
                assert r['copies_bytes']==80*2**20 and r['relocated']*4096==r['relocated_checked_bytes']
                total+=r['acks'];reads+=r['relocated'];migrated+=r['copies_bytes']
        return dict(archive_sha256=digest(data),members=len(z.namelist()),gpu_runs=len(CASES),
                    cost_rows=len(costs),trace_acks=total,remapped=reads,migrated_bytes=migrated,
                    pressure_peak_bytes=summary['peak_bytes'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--pack',action='store_true')
    args=p.parse_args()
    contents=pack() if args.pack else args.path.read_bytes()
    verification=check(contents)
    if args.pack:
        with args.path.open('xb') as f:f.write(contents)
    print(json.dumps(verification,indent=2))
