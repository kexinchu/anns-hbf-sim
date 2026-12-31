"""Independent verification of the portable subset and consistency with the audit."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile
from references import table

BASE=Path(__file__).resolve().parent
EXP=BASE.parent
KIT=EXP/'coordinator/e037-read-checks.zip'

def digest(b):return sha256(b).hexdigest()
def load(p):return json.loads((BASE/p).read_bytes())
def eq(actual,expected):assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-10),(actual,expected)

def compare(result):
    review=load('verified.json')
    full=load('full188-independent.json')
    slow=load('slow-independent.json')
    bycase={k:r for g in review['runs'].values() for k,r in g['cases'].items() if r['channels']==16}
    checks=review['checks']
    count=0
    for tag,group in result['cube'].items():
        for n,v in group['full_by_MiB_per_module'].items():
            x=(full['full'][n]['host_B_per_ps'] if int(n)>32 else bycase[f'{tag}-{n}']['GBps']/1000)
            eq(v,x)
            count+=1
        for start,end in [(1,2),(16,32)]:
            x=checks['full_then_incremental_GBps'][f'16ch-{tag}-{start}to{end}'][1]/1000
            eq(group[f'delta_{start}_{end}'],x)
    assert count==18
    eq(result['cube']['cold-188']['delta_128_160'],full['delta_TBps'])
    for key,row in result['crossing'].items():
        x=checks['crossings']['critical-'+key]
        assert row['channels_run']==x['actual_channels']
        eq(row['symmetric_x16'],x['aggregate_if_symmetric_TBps'])
        eq(row['full'],row['channels_run']*row['symmetric_x16']/16)
    for name,v in result['ablations'].items():
        eq(v['delta'],checks['full_then_incremental_GBps'][f'16ch-{name}-192-1to2'][1]/1000)
        raw=bycase[f'{name}-192-2']
        assert raw['peak']==v['peak_senses'] and raw['port']==v['peak_port']
        eq(raw['core_wait_ps']/raw['n']/1000,v['mean_core_wait_ns'])
        if v['paper'] is not None:
            x=checks['sk_development_comparisons'][name]
            eq(v['paper'],x['reference_TBps'])
            eq(v['pct'],x['delta_error_pct'])
    for tr,row in result['tR_us'].items():
        x=slow[tr]
        eq(x['slope_TBps'],row['delta_1_2'])
        eq(x['full_TBps'][1],row['full_2'])
        eq(x['sense_only_limit_TBps'],row['sense_ceiling'])
        eq(x['id_limit_at_L0_TBps'],row['port_ceiling'])
    for i,t in enumerate(result['same_bank_8_pages_us']):
        q=review['runs']['contrast-001']['cases'][f'bank8-{i}']
        eq(q['time_ps']/1e6,t)
    published=result['public']
    assert published['peaks_matched']==9
    for k,t in published['delta_us'].items():eq(t,checks['service_delta_ns'][k[1]+'ch-'+k.split('_')[-1]]/1000)
    eq(published['max_abs_array_pct'],max(abs(x[2]) for x in checks['array_GBps_ours_paper_delta_pct'].values()))
    spans=review['runs']['service-001']['cases']
    ref=table('external_summary',8)
    eq(published['max_abs_span_pct'],max(abs(r['time_ps']/(1000*float(ref[k]['hbf_span_ns']))-1)*100
                                          for k,r in spans.items()))
    return count

def main():
    with ZipFile(KIT) as z, TemporaryDirectory(dir=BASE) as tmp:
        names=z.namelist()
        assert len(set(names))==len(names) and z.testzip() is None
        files={n.removeprefix('E037/'):z.read(n) for n in names}
        assert all(x.startswith('E037/') and '..' not in Path(x).parts for x in names)
        hashes={line.split('  ',1)[1]:line.split('  ',1)[0] for line in files['SHA256SUMS'].decode().splitlines()}
        assert set(hashes)==set(files)-{'SHA256SUMS'}
        for name,fp in hashes.items():
            assert digest(files[name])==fp
            if name!='README.md':assert files[name]==(EXP/name).read_bytes()
        z.extractall(tmp)
        dest=Path(tmp)/'E037'
        assert {str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()}==set(files)
        for script,out in [('check.py','headline.json'),('figure.py','comparison.svg')]:
            cp=subprocess.run([sys.executable,'-B','-S','coordinator/'+script],cwd=dest,capture_output=True,check=True)
            assert cp.stdout==files['coordinator/'+out]
        ElementTree.fromstring(files['coordinator/comparison.svg'])
        count=compare(json.loads(files['coordinator/headline.json']))
        return dict(archive_sha256=digest(KIT.read_bytes()),file_count=len(files),content_checksums=len(hashes),
                    exact_reproduction=['coordinator/headline.json','coordinator/comparison.svg'],
                    matched_full_windows=count,ablation_groups=5,matched_tR_groups=4)

if __name__=='__main__':print(json.dumps(main(),indent=2))
