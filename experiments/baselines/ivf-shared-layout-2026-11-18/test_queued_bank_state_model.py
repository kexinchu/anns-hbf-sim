"""Remote synthetic semantic tests only; no query/candidate artifact access."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import hashlib,json,resource,signal,socket,time
from pathlib import Path
assert socket.gethostname().startswith('cloudsys02')
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
resource.setrlimit(resource.RLIMIT_CPU,(60,60));signal.alarm(60)
from queued_bank_state_model import simulate_releases
from bank_state_dev_screen import replay
from legacy_simulate import simulate

R=Path(__file__).resolve().parent;D=R/'queued_bank_state_unit_v1'
assert not D.exists();D.mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={str(R/n):sha(R/n) for n in ('test_queued_bank_state_model.py','queued_bank_state_model.py','bank_state_dev_screen.py','legacy_simulate.py')}
(D/'freeze.json').write_text(json.dumps(dict(synthetic_only=True,sources=sources,limits=dict(wall_seconds=60,address_bytes=1024**3)),indent=2))
start=time.monotonic();tests=[]
def run(name,fn):
    fn();tests.append(name)
def eq(a,b):assert abs(a-b)<1e-9,(a,b)
def model(releases,**kw):
    return simulate_releases(releases,banks=1,channels=1,sense_us=2,bytes_per_us=4096,**kw)
def single():
    r=model([(0,'q',[0])]);eq(r['completion_us']['q'],3);assert r['senses']==1
run('manual_one_cold_page',single)
def empty():
    r=model([(7,'q',[])]);eq(r['completion_us']['q'],7);assert r['senses']==0
run('empty_query_ready_boundary',empty)
def cold():
    for banks in (1,2,4):
        for channels in (1,banks):
            for cap in (1,2,32):
                for n in range(1,13):
                    pages=list(range(n))
                    a=simulate_releases([(0,0,pages)],banks=banks,channels=channels,credits=cap,sense_us=2,bytes_per_us=4096)
                    b=simulate([{p:4096 for p in pages}],banks=banks,channels=channels,outstanding=cap,tr=2,cbw=4096,slots=2,full=True)
                    eq(a['completion_us'][0],b['service_us']);assert a['senses']==n
run('216_cold_legacy_parameter_cases',cold)
def coalesce():
    for t in (0,1,2.5):
        r=model([(0,'a',[0]),(t,'b',[0])])
        eq(r['completion_us']['a'],3);eq(r['completion_us']['b'],3)
        assert r['senses']==r['unique_transactions']==1 and r['merged_consumers']==1
run('duplicate_at_release_during_sense_and_transfer',coalesce)
def after():
    a=model([(0,'a',[0]),(4,'b',[0])]);eq(a['completion_us']['b'],5)
    assert a['senses']==1 and a['bank_hits']==1 and a['unique_transactions']==2
    b=model([(0,'a',[0]),(4,'b',[0])],retain_tags=False)
    eq(b['completion_us']['b'],7);assert b['senses']==2
run('postcompletion_hit_still_transfers_and_invalidation',after)
def eviction():
    r=model([(0,'a',[0,1,2]),(10,'b',[0])]);eq(r['completion_us']['a'],7)
    eq(r['completion_us']['b'],13);assert r['senses']==4 and r['final_tags']==[[2,0]]
run('third_page_fifo_eviction',eviction)
def protect():
    r=simulate_releases([(0,0,[0,1,2])],banks=1,channels=1,sense_us=.25,bytes_per_us=4096)
    eq(r['completion_us'][0],3.25);assert r['senses']==3 and r['final_tags']==[[1,2]]
run('slow_transfer_protects_oldest_slot',protect)
def credits():
    one=model([(0,0,[0,1,2])],credits=1);two=model([(0,0,[0,1,2])],credits=2)
    eq(one['completion_us'][0],9);eq(two['completion_us'][0],7)
run('finite_page_credits',credits)
def quiescent():
    first=[0,1,2,3];second=[2,3,4,5]
    r=simulate_releases([(0,'a',first),(30,'b',second)],banks=2,channels=1,sense_us=2,bytes_per_us=4096)
    a=replay(first,[[],[]],banks=2,channels=1,tr=2,bw=4096)
    b=replay(second,a['tags'],banks=2,channels=1,tr=2,bw=4096)
    eq(r['completion_us']['a'],a['H_us']);eq(r['completion_us']['b']-30,b['H_us'])
run('nonoverlap_retained_quiescent_parity',quiescent)
def background():
    # Target eligibility is a modeled producer completion at t=4; no event may
    # deliver its unique page earlier. Common background releases are identical.
    prefix=[(0,'background',[0,1,2])]
    a=model(prefix+[(4,'target',[3])]);b=model(prefix+[(4,'target',[3,4])])
    eq(a['completion_us']['background'],7);eq(b['completion_us']['background'],7)
    eq(a['completion_us']['target'],9);eq(b['completion_us']['target'],11)
    assert a['snapshots']['target']==b['snapshots']['target']
    assert a['completion_us']['target']>=4 and b['completion_us']['target']>=4
run('same_prefix_counterfactual_and_release_causality',background)
def late_empty_prefix():
    r=model([(100,'q',[1])]);eq(r['completion_us']['q'],103)
    assert r['snapshots']['q']['admitted_pages']==0
run('no_unreleased_request_execution',late_empty_prefix)
for p,h in sources.items():assert sha(p)==h
result=dict(complete=True,tests=tests,test_groups=len(tests),elapsed_s=time.monotonic()-start,sources=sources,
            scope='Synthetic semantic verification only; no GPU, query data, natural arrival evidence or workload measurements.')
(D/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
