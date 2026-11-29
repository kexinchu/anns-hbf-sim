"""Observability equivalence plus independent per-command link-stage oracle."""
import copy,json,os,pathlib,subprocess,sys,tempfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from response_queue_reference import predict


def check(rows, size, mode, parents):
    serial=( (64 if mode=='payload-v3' else 80)*1000+93)//94
    request_serial=(16000+(128 if mode=='payload-v3' else 94)-1)//(128 if mode=='payload-v3' else 94)
    chains={};last=-1;free={};media={};finished=set()
    order=['handoff','rx-arrival','accepted','egress-ready','response-issue','delivered']
    for r in rows:
        assert type(r['ps']) is int and r['ps']>=last;last=r['ps']
        action=r['action'];key=(r['channel'],r['id']);t=r['ps']
        if action in order:
            chain=chains.setdefault(key,{})
            assert action not in chain
            assert len(chain)==order.index(action), 'stage order/missing stage'
            chain[action]=t
            if action=='response-issue':
                assert t>=free.get(r['channel'],0),'response serialization overlap'
                free[r['channel']]=t+serial
            if action=='delivered':
                assert t-chain['response-issue']==serial+100
                assert chain['rx-arrival']-chain['handoff']==request_serial+100
        elif action=='sense-media-finish':
            assert key not in media;media[key]=t
        elif action=='sense-finish':
            assert key in media and key not in finished
            assert media[key]==t,'frozen ideal Core changed';finished.add(key)
        else:assert action in ('sense-issue','cache-hit','window-release')
    assert len(chains)==parents*(size//64)
    assert all(len(chain)==6 for chain in chains.values())
    assert set(media)==finished
    return {'commands':len(chains),'accepted_to_egress_ps':sum(c['egress-ready']-c['accepted'] for c in chains.values()),
            'egress_to_response_ps':sum(c['response-issue']-c['egress-ready'] for c in chains.values()),
            'response_to_delivery_ps':sum(c['delivered']-c['response-issue'] for c in chains.values())}

if __name__=='__main__':
    exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else None
    if out:out.mkdir(parents=True,exist_ok=True)
    reports=[];negatives=0
    with tempfile.TemporaryDirectory() as tmp:
        env=dict(os.environ);env.pop('TURNOVER_EVENTS',None);env.pop('PROFILE',None)
        raw=''.join(f'{p*4096}\n' for p in list(range(16))*2)
        for mode in ('service-v2','payload-v3'):
          for size in (256,4096):
            args=[exe,str(size),'4','16',mode];stem=f'{mode}-{size}'
            baseline=subprocess.run(args,input=raw,text=True,capture_output=True,env=env,timeout=90)
            path=pathlib.Path(tmp)/(stem+'.jsonl');traced_env={**env,'TURNOVER_EVENTS':str(path)}
            traced=subprocess.run(args,input=raw,text=True,capture_output=True,env=traced_env,timeout=90)
            assert baseline.returncode==traced.returncode==0,(baseline.stderr,traced.stderr)
            assert (baseline.stdout,baseline.stderr)==(traced.stdout,traced.stderr),'observer changed execution'
            if len(sys.argv)>3:
                old=subprocess.run([sys.argv[3],*args[1:]],input=raw,text=True,capture_output=True,env=env,timeout=90)
                assert old.returncode==0 and (old.stdout,old.stderr)==(traced.stdout,traced.stderr),'old/new execution changed'
            rows=[json.loads(l) for l in path.read_text().splitlines()]
            stats=check(rows,size,mode,32)
            predict(rows,((64 if mode=='payload-v3' else 80)*1000+93)//94)
            reports.append({'mode':mode,'bytes':size,**stats,'exact_observation_equivalence':True})
            for action,field in [('delivered','ps'),('response-issue','id'),('accepted','action'),('sense-media-finish','ps')]:
                bad=copy.deepcopy(rows);r=next(r for r in bad if r['action']==action)
                r[field]='egress-ready' if field=='action' else r[field]+1
                try:check(bad,size,mode,32)
                except (AssertionError,KeyError):negatives+=1
                else:raise AssertionError('corrupt stage accepted')
            if out:
                (out/(stem+'.events.jsonl')).write_text(path.read_text())
                (out/(stem+'.stdout.jsonl')).write_text(traced.stdout)
                (out/(stem+'.stderr.txt')).write_text(traced.stderr)
            saved=path.read_bytes()
            fail=subprocess.run(args,input=raw,text=True,capture_output=True,env=traced_env,timeout=90)
            assert fail.returncode!=0 and path.read_bytes()==saved,'existing evidence overwritten'
        failed=subprocess.run([exe,'256','4','16','service-v2'],input=raw,text=True,capture_output=True,
                              env={**env,'TURNOVER_EVENTS':str(pathlib.Path(tmp)/'missing'/'trace')},timeout=90)
        assert failed.returncode!=0,'bad trace path accepted'
    if out:(out/'report.json').write_text(json.dumps({'cases':reports,'trace_negatives':negatives,'old_binary_compared':len(sys.argv)>3,'performance_ready':False,'hardware_calibrated':False},indent=2)+'\n')
    print(f'PASS: 4 exact observer pairs, {sum(r["commands"] for r in reports)} command chains, {negatives} trace negatives, 5 evidence-path negatives')
