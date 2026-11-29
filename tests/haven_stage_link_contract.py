"""Independent packed-link accounting; no media or hardware timing oracle."""
import copy,json,os,pathlib,subprocess,sys
from fractions import Fraction
ROOT=pathlib.Path(__file__).resolve().parents[1]

def audit(rows,counts,dim,rate):
    free=0;seen=set()
    for r in rows:
        if r['event']!='reserve' or r['stage'] not in ('ingress','egress'):continue
        j=r['job'];response=r['stage']=='egress';key=(j,response)
        assert key not in seen;seen.add(key)
        # Independent SI units and ceil, not C++ integer formula.
        bits=(min(100,counts[j])*96 if response else dim*64+counts[j]*32)
        ps=Fraction(bits,8*rate*10**9)*10**12
        duration=-(-ps.numerator//ps.denominator)
        ready=[x['t'] for x in rows if x['event']==('sort' if response else 'admit') and x['job']==j]
        assert ready==[r['t']], 'stage readiness'
        start=max(free,r['t'])
        assert (r['start'],r['end'])==(start,start+duration), 'link reservation'
        free=start+duration
        completion=[x for x in rows if x['event']==r['stage'] and x['job']==j]
        assert len(completion)==1 and completion[0]['t']==free
        if response:
            assert [x['t'] for x in rows if x['event']=='release' and x['job']==j]==[free]
        else:
            assert all(x['t']>=free for x in rows if x['event']=='submit' and x['job']==j)
    assert len(seen)==2*len(counts)
    assert rows[-1]==dict(event='summary',completed=len(counts),performance_ready=False)

if __name__=='__main__':
    exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    (out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
    cases=[];negatives=0
    counts=[1,33,101];raw='\n'.join(' '.join(map(str,range(n))) for n in counts)+'\n'
    for layout,dim in [('u8-100',100),('u8-128',128),('f32-768',768)]:
      for mode in ['mac32-v1','mac32-stream-frames2-v1']:
        args=[exe,'2','4',mode,layout]
        old=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=60,env=env)
        assert old.returncode==0,old.stderr
        original=[json.loads(x) for x in old.stdout.splitlines()]
        for rate in [1,47,1000000]:
          label=f'{layout}-{mode}-{rate}'
          r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=60,
            env=dict(env,HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS=str(rate),HAVEN_DIAGNOSTICS='1'))
          (out/(label+'.stdout')).write_text(r.stdout);(out/(label+'.stderr')).write_text(r.stderr)
          (out/(label+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n')
          assert r.returncode==0,r.stderr
          rows=list(map(json.loads,r.stdout.splitlines()));audit(rows,counts,dim,rate)
          answers=lambda rr:sorted((x['job'],x['topk']) for x in rr if x['event']=='result')
          assert answers(rows)==answers(original)
          model=json.loads(r.stderr)['model'];assert model['stage_link_ps'] is None
          assert model['stage_link_model']=='packed-v1' and model['stage_link_GBps']==rate
          for stage in ['ingress','egress']:
            bad=copy.deepcopy(rows);x=next(x for x in bad if x['event']=='reserve' and x['stage']==stage)
            x['end']+=1
            try:audit(bad,counts,dim,rate)
            except AssertionError:negatives+=1
            else:raise AssertionError('duration mutation accepted')
          bad=copy.deepcopy(rows)
          x=next(x for x in bad if x['event']=='reserve' and x['stage']=='ingress')
          x['start']+=1;x['end']+=1
          try:audit(bad,counts,dim,rate)
          except AssertionError:negatives+=1
          else:raise AssertionError('idle bubble accepted')
          # Reject incorrect encoding/units even though stage ordering can still hold.
          for wrong_dim,wrong_rate in [(dim+1,rate),(dim,rate*8)]:
            if rate==1000000:continue # ceiling can legitimately mask byte differences
            try:audit(rows,counts,wrong_dim,wrong_rate)
            except AssertionError:negatives+=1
            else:raise AssertionError('encoding/unit mismatch accepted')
          cases.append(label)
    for opts in [dict(HAVEN_STAGE_LINK_MODEL='packed-v1'),dict(HAVEN_STAGE_LINK_GBPS='47'),
      dict(HAVEN_STAGE_LINK_MODEL='other',HAVEN_STAGE_LINK_GBPS='47')]+[
      dict(HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS=x) for x in ['0','-1','nan','1.5','1000001']]:
      r=subprocess.run([exe,'1','1','mac32-v1','u8-100'],input='0\n',text=True,capture_output=True,env=dict(env,**opts))
      assert r.returncode!=0 and not r.stdout;negatives+=1
    r=subprocess.run([exe,'1','1','1000'],input='0\n',text=True,capture_output=True,env=dict(env,HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47'))
    assert r.returncode!=0 and not r.stdout;negatives+=1
    report=dict(valid=True,cases=cases,negative_checks=negatives,answer_differentials=len(cases),
      scope='stage reservation arithmetic and serialization; media readiness is observed, not independently predicted',
      hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
    (out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
