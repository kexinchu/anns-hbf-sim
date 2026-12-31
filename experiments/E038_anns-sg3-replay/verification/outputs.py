"""Check published tables, packaged records, binary fingerprints and regressions."""
import csv
import json
import math
import re
import xml.etree.ElementTree as xml
from zipfile import ZipFile

from history import HERE, CURRENT, sha

E=HERE.parent
AN=E/'analysis'
PUB=AN/'matrix-001'
RAW=E/'results/matrix-001'
PAR=E/'driver/parity-001'


def load(f):
    return json.loads(f.read_text())


def read(f):
    with f.open() as data:
        return list(csv.DictReader(data))


def hashes(file,base):
    lines=file.read_text().splitlines()
    for line in lines:
        d,f=line.split(None,1)
        assert sha(base/f)==d,f
    return len(lines)


def main():
    offline=load(AN/'offline-check.json')
    assert offline['archive_sha256']==sha(PUB/'receipts.zip')
    assert offline['report_sha256']==sha(E/'code/report.py')
    assert offline['check_sha256']==sha(E/'input/check_schedule.py')
    assert offline['changed_ledger_rejected']
    assert all(sha(PUB/name)==val for name,val in offline['reproduced'].items())
    expected=load(HERE/'matrix.json')
    assert not expected['partial'] and len(expected['passes'])==12
    stats={r['name']:load(RAW/'raw'/r['name']/'stats.json') for r in expected['passes']}
    report=read(PUB/'summary.csv')
    for row,check in zip(report,expected['passes'],strict=True):
        name=row['mode']+'-'+row['tr_us']+'-r'+row['rep']
        assert name==check['name']
        s=stats[name]
        for field in ('wall_ms','qps','mean_ms','p99_ms'):
            assert math.isclose(float(row[field]),check[field],abs_tol=1e-11)
        assert row['meets_38k']==str(check['pass_38k'])
        assert row['meets_mean']==str(check['mean_under_10ms'])
        assert math.isclose(float(row['delta_to_limit_us']),-check['slack_us'],abs_tol=1e-10)
        for field,val in [('useful_GBs','useful_TBps'),('returned_GBs','wire_TBps')]:
            assert math.isclose(float(row[field]),1000*check[val],abs_tol=1e-9)
        for field,val in [('front','front'),('pre','pre'),('post','post'),('score_free','free'),
                          ('score_penalty','contention'),('wait','idle')]:
            assert math.isclose(float(row[field+'_ms']),check['cost_ms'][val],abs_tol=1e-11)
        for label in ('host','bank','core','egress','response'):
            assert math.isclose(float(row[label+'_wait_us_per_page']),s[label+'_wait_ps']/s['pages']/1e6)
        for f in ('wall_ticks','delivered','senses','cache_hits','peak_slots','peak_qd','peak_sink','peak_arb',
                  'peak_port','peak_ingress','peak_egress','peak_accepted','events'):
            assert int(row[f])==s[f]
    svg=xml.parse(PUB/'sensitivity.svg')
    labels=list(svg.getroot().itertext())
    assert all(format(point['pooled_qps'],',.0f') in labels for point in expected['pairs'])
    assert any('Only one pass clears' in t for t in labels)
    with ZipFile(PUB/'receipts.zip') as z:
        assert len(z.namelist())==37 and set(z.namelist())=={'run.json'}|{
            f'raw/{name}/{file}' for name in stats for file in ('groups.csv','stats.json','receipt.json')}
        assert all(z.read(n)==(RAW/n).read_bytes() for n in z.namelist())
    pack=load(E/'input/input-001.json')
    assert sha(E/'input/input-001.zip')==pack['sha256']
    for file,dig in pack['files'].items():
        assert sha(E/'results/input-001'/file)==dig
    with ZipFile(E/'input/input-001.zip') as z:
        assert len(z.namelist())==6 and all(z.read(n)==(E/'results/input-001'/n).read_bytes() for n in z.namelist())
    programs=hashes(AN/'binaries-001.sha256',CURRENT)
    tests=(AN/'ctest-001.txt').read_text()
    ids=re.findall(r'\d+/145 Test\s+#(\d+): .*?\bPassed\b',tests)
    assert sorted(map(int,ids))==list(range(1,146)) and '100% tests passed' in tests
    assert all(re.search(k+r'.*?\bPassed\b',tests) for k in ('detailed_read_contract','sg3_read_contract','anns_sg3_contract'))
    manifest=load(PAR/'run.json')
    assert manifest['status']=='completed' and manifest['exit_code']==0
    assert all(sha(CURRENT/k)==d for k,d in manifest['sha256'].items())
    files=hashes(PAR/'SHA256SUMS',PAR)
    total=0
    for n,d in manifest['results'].items():
        assert d['status']=='pass' and not d['differences'] and not d['other_differences']
        root=PAR/'raw'/n
        a=read(root/'reference.csv')
        trial=read(root/'candidate/trace.csv')
        assert len(a)==len(trial)==d['pages']
        assert sorted(a,key=lambda r:r['id'])==sorted(trial,key=lambda r:r['id'])
        assert sorted(int(x['id']) for x in a)==list(range(1,len(a)+1))
        t=0
        for x in sorted(int(x['done']) for x in a):
            t=max(t,3*x)+4096
        assert t==load(root/'candidate/stats.json')['wall_ticks']
        total+=len(a)
    personal=load(HERE/'parity-001.json')
    assert all(x['differences']==0 for x in personal['checks'])
    assert personal['app_sha']==sha(RAW/'raw/anns_sg3_replay')
    assert personal['app_source']==sha(RAW/'raw/anns_sg3_replay.cpp')
    return dict(ctest_passes=len(ids),binary_hashes=programs,driver_parity_manifest_files=files,
                driver_parity_cases=len(manifest['results']),driver_parity_pages=total,
                reviewer_parity_cases=len(personal['checks']),reviewer_parity_pages=sum(x['pages'] for x in personal['checks']),
                archived_receipts=37,archived_input_files=6,report_rows=len(report),pooled_points=6,
                total_pages=sum(s['pages'] for s in stats.values()),total_events=sum(s['events'] for s in stats.values()),
                summary_sha=sha(PUB/'summary.csv'),svg_sha=sha(PUB/'sensitivity.svg'),
                receipts_sha=sha(PUB/'receipts.zip'))


if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(),indent=2))
