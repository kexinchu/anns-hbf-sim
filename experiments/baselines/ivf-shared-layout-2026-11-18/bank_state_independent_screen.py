"""SOURCE ONLY: frozen-prefix bank-state test adapter. No policy fitting.

Consumes already independently audited fullADC20/50/100k page sets. It never
reads raw vectors/groundtruth and never uses the audits' quality-label fields.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,resource,signal,socket,time
from collections import deque
from pathlib import Path
import numpy as np
from bank_state_dev_screen import replay
KS=(20000,50000,100000)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()

def main():
    assert socket.gethostname()=='kexin-server'
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True)
    fp=Path(ap.parse_args().freeze);F=json.loads(fp.read_text());fh=sha(fp)
    assert F['authorized_independent_state_replay'] is True
    assert F['limits']==dict(wall_seconds=120,memory_bytes=4*1024**3)
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(120,120));signal.alarm(120)
    start=time.monotonic();source=Path(__file__).resolve()
    required={str(source),str(source.with_name('bank_state_dev_screen.py')),
              F['membership'],F['development_audit'],F['test_audit'],F['policy_freeze']}
    assert required<=set(F['input_sha256'])
    def check():
        assert sha(fp)==fh
        for p,h in F['input_sha256'].items():assert sha(p)==h
    check()
    assert F['state_policy']==dict(reference_R=50000,tag_policy='FIFO2-no-promotion',
        target_order='initial_hits_then_sorted_misses',prefix='development_then_test_manifest_order',
        queue_state='previous_reference_complete',gpu_payload_cache=False)
    membership=json.loads(Path(F['membership']).read_text())
    development=membership['train_ids']+membership['calibration_ids'];test=membership['test_ids']
    assert len(set(development+test))==len(development)+len(test)
    audits=[]
    for name,ids in (('development_audit',development),('test_audit',test)):
        path=Path(F[name]);a=json.loads(path.read_text())
        assert a['complete'] and a['query_ids']==ids and len(a['rows'])==3*len(ids)
        index={(r['qid'],r['R']):r for r in a['rows']}
        assert set(index)=={(q,k) for q in ids for k in KS}
        audits.append((path.parent,index))
    D=Path(F['output']);assert not D.exists();D.mkdir()
    artifacts={};state=[[] for _ in range(256)];rows=[]
    def pages_for(audit,q,k):
        base,index=audit;p=base/'arms'/f'q{q}_r{k}.npz';ref=index[q,k]
        assert sha(p)==ref['artifact_sha256'];artifacts[str(p)]=ref['artifact_sha256']
        z=np.load(p);pages=z['pages'];assert len(pages)==ref['raw_pages']
        assert np.all(pages[1:]>pages[:-1])
        return pages,ref['hbf_service_us']
    def run(pages,cold,initial):
        if set(map(int,pages))&{p for b in initial for p in b}:return replay(pages,initial)
        tags=[deque(b,maxlen=2) for b in initial]
        for p in map(int,pages):tags[p%256].append(p)
        return dict(H_us=cold,hits=0,senses=len(pages),tags=[list(b) for b in tags])
    for q in development:
        pages,cold=pages_for(audits[0],q,50000);state=run(pages,cold,state)['tags']
    prefix_sha=hashlib.sha256(json.dumps(state).encode()).hexdigest()
    for qi,q in enumerate(test):
        before=hashlib.sha256(json.dumps(state).encode()).hexdigest();next_state=None;sets=[]
        for k in KS:
            pages,cold=pages_for(audits[1],q,k);sets.append(set(map(int,pages)))
            if qi==0:assert abs(replay(pages,[[] for _ in range(256)])['H_us']-cold)<1e-7
            warm=run(pages,cold,state)
            assert before==hashlib.sha256(json.dumps(state).encode()).hexdigest()
            rows.append(dict(qid=q,R=k,pages=len(pages),cold_H_us=cold,warm_H_us=warm['H_us'],
                             initial_hits=warm['hits'],state_sha256=before))
            if k==50000:next_state=warm['tags']
        assert sets[0]<=sets[1]<=sets[2];state=next_state
    check()
    for p,h in artifacts.items():assert sha(p)==h
    result=dict(complete=True,freeze_sha256=fh,development_prefix_queries=len(development),
        test_queries=len(test),initial_test_state_sha256=prefix_sha,rows=rows,
        artifact_sha256=artifacts,elapsed_s=time.monotonic()-start,
        scope='Fixed development prefix then test reference50k sequence. Counterfactual arms share state; no labels/features/fitting. Conditional bank model, no actual arrival backlog or physical HBF measurement.')
    with (D/'complete.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','artifact_sha256')}),flush=True)

if __name__=='__main__':main()
