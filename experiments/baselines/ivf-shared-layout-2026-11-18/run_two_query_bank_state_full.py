"""SOURCE ONLY: frozen two-query same-GPU burst versus idle, no quality reads."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
from queued_bank_state_model import simulate_releases
KS=(20000,50000,100000)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
    assert socket.gethostname()=='kexin-server'
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True)
    fp=Path(ap.parse_args().freeze);F=load(fp);fh=sha(fp)
    assert F['authorized'] is True and F['phase'] in ('development8','test')
    assert F['limits']==dict(wall_seconds=1800,memory_bytes=4*1024**3)
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800)
    source=Path(__file__).resolve();start=time.monotonic()
    required={str(source),str(source.with_name('queued_bank_state_model.py')),F['membership'],
              F['layout'],F['development_gpu_complete']}
    if F['phase']=='test':required|={F['test_gpu_complete'],F['policy_freeze']}
    if F['serving_complete'] is not None:required.add(F['serving_complete'])
    assert required<=set(F['input_sha256'])
    def check():
        assert sha(fp)==fh
        for p,h in F['input_sha256'].items():assert sha(p)==h
    check()
    if F['phase']=='test':
        frozen_policy=load(F['policy_freeze'])
        assert frozen_policy['complete'] and frozen_policy['test_used_for_selection'] is False
    assert F['policy']==dict(background_R=50000,background_assignment='train_ids[i%256]',
        schedules=['idle','two_query_burst'],gpu='single_FCFS_measured_producer',
        tags='FIFO2_retained',page_order='sorted',quality_access=False)
    m=load(F['membership']);train=m['train_ids'];cal=m['calibration_ids'];test=m['test_ids']
    assert len(train)==256 and len(cal)==128 and len(test)==512
    if F['phase']=='development8':targets=cal[:8];backgrounds=train[:8]
    else:targets=test;backgrounds=[train[i%256] for i in range(len(test))]
    assert F['target_query_ids']==targets and F['background_query_ids']==backgrounds
    layout=np.load(F['layout']);counts=layout['counts'];offsets=layout['offsets']
    dynamic={};inputs={};pagecache={}
    def ingestion(path,ids):
        path=Path(path);complete=load(path);assert complete['complete'] and complete['query_ids']==ids
        rp=path.parent/'rows.jsonl';assert sha(rp)==complete['rows_sha256'];dynamic[str(rp)]=sha(rp)
        rows=[json.loads(x) for x in rp.read_text().splitlines()];assert len(rows)==9*len(ids)
        groups={}
        for row in rows:groups.setdefault((row['qid'],row['R']),[]).append(row)
        assert set(groups)=={(q,k) for q in ids for k in KS}
        for key,rr in groups.items():
            assert len(rr)==3 and {r['repeat'] for r in rr}=={0,1,2}
            assert len({r['positions_sha256'] for r in rr})==1
            inputs[key]=(path.parent,complete,rr)
    ingestion(F['development_gpu_complete'],train+cal)
    if F['phase']=='test':ingestion(F['test_gpu_complete'],test)
    def data(q,k):
        key=(q,k)
        if key in pagecache:return pagecache[key]
        base,complete,rr=inputs[key];path=base/f'q{q}_r{k}.npz'
        assert sha(path)==complete['candidate_sha256'][path.name];dynamic[str(path)]=sha(path)
        z=np.load(path);pos=z['positions'];cells=z['cells'].astype('i8')
        assert int(z['query_id'])==q and int(z['r'])==k and pos.shape==(k,) and pos.dtype==np.dtype('i4')
        assert hashlib.sha256(pos.tobytes()).hexdigest()==rr[0]['positions_sha256']
        assert len(cells)==len(set(map(int,cells)))==317 and np.all((cells>=0)&(cells<len(counts)))
        ends=np.r_[0,np.cumsum(counts[cells])];assert np.array_equal(z['ends'],ends)
        assert np.all(pos[1:]>pos[:-1]) and pos[0]>=0 and pos[-1]<ends[-1]
        j=np.searchsorted(ends,pos,side='right')-1;c=cells[j]
        addr=(c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+(pos-ends[j])*132
        pages=np.unique(np.r_[addr//4096,(addr+131)//4096])
        P=float(np.median([r['wall_us'] for r in rr]));assert np.isfinite(P) and P>0
        pagecache[key]=(pages,P);return pages,P
    serving={}
    if F['serving_complete'] is not None:
        assert F['phase']=='test'
        sp=Path(F['serving_complete']);s=load(sp);assert s['complete'] and s['query_ids']==test and not s.get('skipped',False)
        rp=sp.parent/'rows.jsonl';assert sha(rp)==s['rows_sha256'];dynamic[str(rp)]=sha(rp)
        for row in map(json.loads,rp.read_text().splitlines()):serving.setdefault((row['qid'],row['policy']),[]).append(row)
        assert set(serving)=={(q,n) for q in test for n in s['qualified_policies']}
        for (q,_),rr in serving.items():
            assert len(rr)==3 and {r['repeat'] for r in rr}=={0,1,2} and len({r['R'] for r in rr})==1
            assert all(r['positions_sha256']==inputs[q,r['R']][2][0]['positions_sha256'] for r in rr)
    D=Path(F['output']);assert not D.exists();D.mkdir();rows=[];bgcache={};coldcache={}
    for q,bq in zip(targets,backgrounds):
        bgpages,Pbg=data(bq,50000)
        if bq not in bgcache:bgcache[bq]=simulate_releases([(0,'background',bgpages)])
        bg=bgcache[bq];Hbg=bg['completion_us']['background'];tags={p for bank in bg['final_tags'] for p in bank}
        actions=[(f'fixed_{k}',k,data(q,k)[1]) for k in KS]
        actions += [(name,rr[0]['R'],float(np.median([r['closed_loop_producer_us'] for r in rr])))
                    for (qid,name),rr in serving.items() if qid==q]
        sets=[set(map(int,data(q,k)[0])) for k in KS];assert sets[0]<=sets[1]<=sets[2]
        for name,k,Ptarget in actions:
            assert np.isfinite(Ptarget) and Ptarget>0
            pages,_=data(q,k);resident_hits=len(set(map(int,pages))&tags)
            for schedule in ('idle','two_query_burst'):
                # Times inside event model are relative to background raw-ready.
                gpu_start=Hbg if schedule=='idle' else 0.;release=gpu_start+Ptarget
                fast=release>=Hbg and resident_hits==0
                if fast:
                    if (q,k) not in coldcache:coldcache[q,k]=simulate_releases([(0,'target',pages)])
                    target_end=release+coldcache[q,k]['completion_us']['target'];bg_end=Hbg
                    raw_state=dict(queued_unique_pages=0,admitted_pages=0)
                    if F['phase']=='development8':
                        full=simulate_releases([(0,'background',bgpages),(release,'target',pages)])
                        assert abs(full['completion_us']['target']-target_end)<1e-7
                        assert abs(full['completion_us']['background']-bg_end)<1e-7
                        assert full['snapshots']['target']['queued_unique_pages']==0
                        assert full['snapshots']['target']['admitted_pages']==0
                else:
                    pair=simulate_releases([(0,'background',bgpages),(release,'target',pages)])
                    target_end=pair['completion_us']['target'];bg_end=pair['completion_us']['background']
                    raw_state={n:pair['snapshots']['target'][n] for n in ('queued_unique_pages','admitted_pages')}
                app_arrival=Pbg+Hbg if schedule=='idle' else 0.
                rows.append(dict(qid=q,background_qid=bq,action=name,R=k,schedule=schedule,
                    background_P_us=Pbg,target_P_us=Ptarget,background_alone_H_us=Hbg,
                    target_gpu_start_absolute_us=Pbg+gpu_start,target_raw_ready_absolute_us=Pbg+release,
                    target_application_arrival_us=app_arrival,target_completion_absolute_us=Pbg+target_end,
                    target_application_latency_us=Pbg+target_end-app_arrival,
                    target_from_own_gpu_start_us=target_end-gpu_start,target_raw_wait_and_service_us=target_end-release,
                    background_completion_absolute_us=Pbg+bg_end,background_delay_vs_alone_us=bg_end-Hbg,
                    completed_background_tag_intersection=resident_hits,zero_overlap_fastpath=fast,raw_ready_state=raw_state))
        # Avoid retaining the entire test page domain; backgrounds may recur cyclically.
        for k in KS:pagecache.pop((q,k),None);coldcache.pop((q,k),None)
        with (D/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(qid=q,rows=len(rows),elapsed_s=time.monotonic()-start))+'\n');f.flush()
    check()
    for p,h in dynamic.items():assert sha(p)==h
    result=dict(complete=True,freeze_sha256=fh,phase=F['phase'],pairs=len(targets),rows=rows,
                artifact_sha256=dynamic,elapsed_s=time.monotonic()-start,
                scope='Actual candidate-only demands and producer medians; synthetic idle/two-query burst single-GPU FCFS. Not steady saturation/natural arrival/physical HBF E2E. No test quality read or fitted state policy.')
    with (D/'complete.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(complete=True,pairs=len(targets),rows=len(rows),elapsed_s=result['elapsed_s'])),flush=True)
if __name__=='__main__':main()
