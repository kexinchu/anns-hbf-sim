"""SOURCE ONLY actual closed-loop producer timing; frozen runtime API required.

No GT/raw vectors/quality audit is opened. Inputs include all-R candidate-only
references from the same frozen index/routes. No GPU run until root freeze.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,struct,subprocess,time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate');O=R/'resident6'
POLICY_NAMES=('fixed_20000','fixed','fixed_100000','n_only','laet_transfer','confidence')
FROZEN_POLICY_NAMES={'fixed','n_only','laet_transfer','confidence'}

class StaticWidth:
    required_features='none'
    def __init__(self,r):self.r=r
    def predict(self,**kwargs):return self.r

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())

def main():
    assert socket.gethostname()=='kexin-server'
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True)
    fp=Path(ap.parse_args().freeze);F=load(fp);fh=sha(fp)
    assert F['authorized'] and F['entrypoint']=='serve_strong_policy_grid.py'
    assert F['passes']==3 and F['r_values']==[20000,50000,100000]
    assert F['policy_names']==list(POLICY_NAMES)
    assert F['order_rule']=='rotate_query_index_plus_repeat'
    required_sources={'serve_strong_policy_grid.py','strong_policy_features.py','strong_policy_routed_features.py','policy_runtime.py','adaptive_r_policy.py',
       'strong_selector.py','partial_adc_fixed6.py','adaptive_native_producer.py','bounded_select.py','radix_select.py'}
    assert required_sources<=set(F['source_sha256'])
    required_inputs={F['membership_path'],F['routes_path'],F['routing_aux_path'],F['policy_bundle_path'],F['reference_complete'],
       str(B/'imi-layout.npz'),str(B/'imi-centers.npz'),str(B/'query.bin'),
       str(O/'pq8x6_centroids_canonical.npy'),str(O/'full6_complete_audit.json')}
    assert required_inputs<=set(F['input_sha256'])
    assert {str(O/f'full_pq8x6_file{d}.bin') for d in (0,1)}<=set(F['input_stats'])
    def check():
        assert sha(fp)==fh
        for n,h in F['source_sha256'].items():assert sha(R/n)==h
        for p,h in F['input_sha256'].items():assert sha(p)==h
        for p,s in F['input_stats'].items():assert stat(p)==s
    check()
    bundle=load(F['policy_bundle_path'])
    assert bundle['complete'] and bundle['test_used_for_selection'] is False
    qualified={n for n,spec in bundle['policies'].items() if spec['qualified']}
    assert qualified==FROZEN_POLICY_NAMES
    assert sha(F['policy_bundle_path'])=='f71959b4ae91c25ed9dba42b5ddd6230b636e356637f83814204abb882b1139f'
    unqualified={n:spec for n,spec in bundle['policies'].items() if not spec['qualified']}
    if not qualified:
        D=Path(F['output']);assert not D.exists();D.mkdir()
        save(D/'complete.json',dict(complete=True,freeze_sha256=fh,skipped=True,
             reason='No calibration-qualified policy; no GPU work performed',unqualified_policies=unqualified))
        return
    membership=load(F['membership_path']);qids=F['query_ids']
    assert F['phase']=='test' and qids==membership['test_ids'] and len(set(qids))==len(qids)
    reference_path=Path(F['reference_complete']);reference=load(reference_path)
    assert reference['complete'] and reference['query_ids']==qids
    assert sha(reference_path.parent/'rows.jsonl')==reference['rows_sha256']
    # Candidate-only extraction rows, never the raw quality audit.
    rr=[json.loads(s) for s in (reference_path.parent/'rows.jsonl').read_text().splitlines()]
    assert len(rr)==9*len(qids)
    expected={}
    for row in rr:
        key=(row['qid'],row['R'])
        pair=(row['positions_sha256'],row['scores_sha256'])
        if key in expected:assert expected[key]==pair
        expected[key]=pair
    assert set(expected)=={(q,k) for q in qids for k in F['r_values']}
    lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
    import numpy as np,cupy as cp
    from adaptive_native_producer import ResidentProducer
    from strong_selector import StrongSelector
    from strong_policy_routed_features import compile_full8,geometry_features,runtime_features
    # Runtime adapter ownership: baseline agent. It must verify its artifact hashes
    # and expose immutable policies, no fitting/labels/query-id lookup.
    from policy_runtime import load_frozen
    policies=load_frozen(F['policy_bundle_path'])
    assert set(policies)==FROZEN_POLICY_NAMES
    assert policies['fixed'].predict()==50000
    policies['fixed']=StaticWidth(50000)
    policies.update(fixed_20000=StaticWidth(20000),fixed_100000=StaticWidth(100000))
    assert set(policies)==set(F['policy_names'])
    policy_names=tuple(F['policy_names'])
    assert {n:policies[n].required_features for n in policy_names}==F['feature_kinds']
    if 'fixed' in policies:assert policies['fixed'].required_features=='none'
    if 'n_only' in policies:assert policies['n_only'].required_features=='n'
    assert set(F['feature_kinds'].values())<={'none','n','geometry','confidence'}
    counts=np.load(B/'imi-layout.npz')['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
    centers=np.load(B/'imi-centers.npz')['centers'];book=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)
    routes=np.load(F['routes_path']);ri={int(q):i for i,q in enumerate(routes['query_ids'])}
    aux=np.load(F['routing_aux_path'])
    assert np.array_equal(aux['query_ids'],routes['query_ids'])
    assert aux['half_scores'].shape==(len(routes['query_ids']),2,1024)
    assert aux['half_scores'].dtype==np.float32 and np.isfinite(aux['half_scores']).all()
    kernel=compile_full8();cp.cuda.Device().synchronize();cp.get_default_memory_pool().free_all_blocks()
    flush=cp.empty(256*1024**2,'u1')
    p=ResidentProducer(6,[O/f'full_pq8x6_file{d}.bin' for d in (0,1)],book,counts,starts,centers,
                      max_r=100000,reserve_bytes=8388608,expected_file_sha=load(O/'full6_complete_audit.json')['file_sha256'])
    scores=cp.empty(p.max_n,'f4');selector=StrongSelector(p.max_n,100000,p.stream)
    cases={}
    with (B/'query.bin').open('rb') as f:
        assert struct.unpack('<II',f.read(8))==(10000,128)
        for qi in qids:
            f.seek(8+128*qi);q=np.frombuffer(f.read(128),'u1').astype('f4')
            cells=routes['probes'][ri[qi]].astype('i8')
            assert len(cells)==len(np.unique(cells))==317 and np.all((cells>=0)&(cells<len(counts)))
            assert int(counts[cells].sum())>=100000
            cases[qi]=(q,cells,aux['half_scores'][ri[qi]])
    def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    def execute(q,cells,half_scores,policy):
        # Only this whole endpoint is timed. No phase timers on primary path.
        start=time.perf_counter_ns();p.prepare(cells,q)
        with p.stream:
            p.setup();kernel((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,scores))
        geometry=None;runtime=None
        if policy.required_features in ('geometry','confidence'):
            geometry=geometry_features(q,cells,half_scores)
        if policy.required_features=='confidence':
            runtime=runtime_features(selector,scores[:p.n],p.stream)
        chosen=policy.predict(q=q,geometry=geometry,runtime=runtime,N=p.n)
        assert isinstance(chosen,(int,np.integer)) and int(chosen) in F['r_values']
        chosen=int(chosen)
        with p.stream:selected=selector.select(scores[:p.n],chosen)
        p.stream.synchronize()
        elapsed=(time.perf_counter_ns()-start)/1000
        return chosen,selected,elapsed
    # Warm all policies and selectors against the same first frozen query.
    q,cells,half_scores=cases[qids[0]]
    for name in policy_names:execute(q,cells,half_scores,policies[name])
    with p.stream:
        for k in (10,20000,50000,100000):selector.select(scores[:p.n],k)
    p.stream.synchronize();p.snap('all_policy_warm_common_arena')
    D=Path(F['output']);assert not D.exists();D.mkdir()
    save(D/'memory.json',dict(producer=p.ledger,score_bytes=scores.nbytes,flush_bytes=flush.nbytes,
                             raw_staging_bytes=14400000,max_n=p.max_n,selector=selector.ledger()))
    rows=[];choices={}
    for rep in range(3):
        for qi_index,qi in enumerate(qids):
            q,cells,half_scores=cases[qi]
            for j in range(len(policy_names)):
                name=policy_names[(j+qi_index+rep)%len(policy_names)]
                flush.fill(rep+1);cp.cuda.Device().synchronize()
                chosen,selected,wall=execute(q,cells,half_scores,policies[name])
                # Untimed diagnostic only; no CPU selected-position hop in endpoint.
                pos=np.sort(cp.asnumpy(selected,stream=p.stream).astype('i4'))
                host=cp.asnumpy(scores[:p.n],stream=p.stream)
                ph,sh=ah(pos),ah(host);assert (ph,sh)==expected[qi,chosen]
                key=(qi,name)
                if key in choices:assert choices[key]==chosen
                choices[key]=chosen
                row=dict(qid=qi,policy=name,R=chosen,repeat=rep,N=p.n,closed_loop_producer_us=wall,
                         positions_sha256=ph,scores_sha256=sh,query_index=qi_index,order_slot=j)
                rows.append(row)
                with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
            print('SERVED',rep,qi,flush=True)
    check();assert len(rows)==3*len(policy_names)*len(qids)
    assert sha(reference_path.parent/'rows.jsonl')==reference['rows_sha256']
    save(D/'complete.json',dict(complete=True,freeze_sha256=fh,query_ids=qids,rows=len(rows),
         rows_sha256=sha(D/'rows.jsonl'),policy_bundle_sha256=sha(F['policy_bundle_path']),selector=selector.ledger(),
         qualified_policies=sorted(qualified),measured_policies=list(policy_names),unqualified_policies=unqualified,
         fixed_grid_scope='All predeclared static R20k/50k/100k controls; best test fixed width is hindsight, not prospectively selected.',
         scope='Actual fixed-index closed-loop producer: setup/ADC, required features/D2H, CPU prediction and selectedR. No routing/raw rerank/physicalHBF/queueing E2E. No test labels read.'))

if __name__=='__main__':main()
