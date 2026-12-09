"""SOURCE ONLY remote metadata freezer; execution needs root's later phase gate.

Default output is NOT authorized. No workload replay, GPU or query-label fitting.
"""
import argparse,hashlib,json,os,socket
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
    assert socket.gethostname()=='kexin-server'
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['two_query_full','quiescent'],required=True)
    p.add_argument('--membership',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True);p.add_argument('--policy-sha256',required=True)
    p.add_argument('--development-gpu',type=Path);p.add_argument('--test-gpu',type=Path)
    p.add_argument('--serving',type=Path);p.add_argument('--serving-sha256')
    p.add_argument('--test-gpu-sha256')
    p.add_argument('--development-audit',type=Path);p.add_argument('--test-audit',type=Path)
    p.add_argument('--test-audit-sha256')
    p.add_argument('--freeze-output',type=Path,required=True)
    p.add_argument('--result-output',type=Path,required=True)
    p.add_argument('--authorize',action='store_true')
    a=p.parse_args()
    for name,value in vars(a).items():
        if isinstance(value,Path):setattr(a,name,value.resolve())
    m=load(a.membership);policy=load(a.policy)
    assert m['complete'] and len(m['train_ids'])==256 and len(m['calibration_ids'])==128 and len(m['test_ids'])==512
    assert len(set(m['train_ids']+m['calibration_ids']+m['test_ids']))==896
    assert sha(a.policy)==a.policy_sha256
    assert policy['complete'] and policy['test_used_for_selection'] is False
    inputs=[Path(__file__).resolve(),a.membership,a.policy]
    if a.mode=='two_query_full':
        assert all(x is not None for x in (a.development_gpu,a.test_gpu,a.serving,a.test_gpu_sha256,a.serving_sha256))
        old=R/'run_two_query_bank_state.py';driver=R/'run_two_query_bank_state_full.py'
        assert sha(old)=='72bc670180a7ea7c3533b7226d5f6b34feb0602e799e0b4a11bea5c6b28ea078'
        expected=old.read_text().replace('dict(wall_seconds=600,memory_bytes=4*1024**3)',
            'dict(wall_seconds=1800,memory_bytes=4*1024**3)').replace(
            'resource.setrlimit(resource.RLIMIT_CPU,(600,600));signal.alarm(600)',
            'resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800)')
        assert driver.read_text()==expected,'full driver must differ by budget only'
        model=R/'queued_bank_state_model.py'
        assert sha(model)=='411a19c5662f32e77225235c7ce97c0b2e94b59c282cdc89a69d15138aa762de'
        assert sha(a.development_gpu)=='02814add25bf06670ef57ccce40537b8e8540093869b4aa438e78ace02fef09e'
        assert sha(a.test_gpu)==a.test_gpu_sha256 and sha(a.serving)==a.serving_sha256
        dev=load(a.development_gpu);test=load(a.test_gpu);serve=load(a.serving)
        assert dev['complete'] and dev['query_ids']==m['train_ids']+m['calibration_ids']
        assert test['complete'] and test['query_ids']==m['test_ids']
        assert serve['complete'] and serve['query_ids']==m['test_ids'] and not serve.get('skipped',False)
        assert serve['policy_bundle_sha256']==a.policy_sha256
        layout=Path('/data/bigann1b-gate/imi-layout.npz')
        inputs += [old,driver,model,a.development_gpu,a.test_gpu,a.serving,layout]
        F=dict(authorized=a.authorize,phase='test',limits=dict(wall_seconds=1800,memory_bytes=4*1024**3),
            membership=str(a.membership),layout=str(layout),development_gpu_complete=str(a.development_gpu),
            test_gpu_complete=str(a.test_gpu),serving_complete=str(a.serving),policy_freeze=str(a.policy),
            output=str(a.result_output),target_query_ids=m['test_ids'],
            background_query_ids=[m['train_ids'][i%256] for i in range(512)],
            policy=dict(background_R=50000,background_assignment='train_ids[i%256]',
                schedules=['idle','two_query_burst'],gpu='single_FCFS_measured_producer',
                tags='FIFO2_retained',page_order='sorted',quality_access=False))
    else:
        assert all(x is not None for x in (a.development_audit,a.test_audit,a.test_audit_sha256))
        assert sha(a.test_audit)==a.test_audit_sha256
        dev=load(a.development_audit);test=load(a.test_audit)
        assert dev['complete'] and dev['query_ids']==m['train_ids']+m['calibration_ids']
        assert test['complete'] and test['query_ids']==m['test_ids']
        inputs += [R/'bank_state_independent_screen.py',R/'bank_state_dev_screen.py',a.development_audit,a.test_audit]
        F=dict(authorized_independent_state_replay=a.authorize,limits=dict(wall_seconds=120,memory_bytes=4*1024**3),
            membership=str(a.membership),development_audit=str(a.development_audit),test_audit=str(a.test_audit),
            policy_freeze=str(a.policy),output=str(a.result_output),state_policy=dict(reference_R=50000,
                tag_policy='FIFO2-no-promotion',target_order='initial_hits_then_sorted_misses',
                prefix='development_then_test_manifest_order',queue_state='previous_reference_complete',gpu_payload_cache=False))
    assert not a.result_output.exists() and not a.freeze_output.exists()
    F['input_sha256']={str(x.resolve()):sha(x) for x in inputs}
    with a.freeze_output.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(mode=a.mode,authorized=a.authorize,freeze=str(a.freeze_output),freeze_sha256=sha(a.freeze_output))))
if __name__=='__main__':main()
