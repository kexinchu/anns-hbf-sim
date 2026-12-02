#!/usr/bin/env python3
"""Small correctness suite only. Never downloads data or runs GPU/large graphs."""
import argparse,copy,hashlib,json,pathlib,subprocess,traceback
from fixture import make_fixture
from runner import Run
from oracle import audit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bridge',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    index=1
    while (args.out/f'run-{index:03}').exists():index+=1
    out=args.out/f'run-{index:03}';out.mkdir()
    f,b=make_fixture();(out/'fixture.json').write_text(json.dumps(f,indent=2)+'\n')
    summary={'cases':{},'mutations':{},'performance_ready':False,'nodes':32}
    cases=[('default',{}),('one-slot',{'slots':1,'cache_pages':1}),('two-slot',{'slots':2,'cache_pages':1}),('reverse',{'reverse':True}),('slow-compute',{'compute':1000000}),('slow-media',{'sense':1000000}),('no-prefetch',{'r':0}),('full-explore',{'beam':32,'width':4}),('wide',{'width':4}),('tight-memory',{'budget':7424}),('tie',{'query':[25,2,0,0]})]
    saved={}
    try:
        for name,params in cases:
            for mode in 'ABC':
                p=dict(params);q=p.pop('query',[20,0,0,0]);prefix=out/(name+'-'+mode)
                ev=Run(f,b,args.bridge.resolve(),prefix,mode,q,**p).execute()
                rows=[json.loads(x) for x in pathlib.Path(str(prefix)+'.bridge.jsonl').read_text().splitlines()]
                result=audit(f,b,ev,rows);summary['cases'][name+'-'+mode]=result;saved[name,mode]=(ev,rows)
                if name=='full-explore':assert result['recall_at_3']==1,'full exploration must match brute force'
            def decisions(m):return [(x['frontier'],x['selected']) for x in saved[name,m][0] if x['event']=='decision']
            assert decisions('A')==decisions('B'),'A/B mismatch'
            if name=='no-prefetch':assert decisions('A')==decisions('C'),'r=0 mismatch'
        assert any(v['eager_activations'] for k,v in summary['cases'].items() if k.endswith('-C')),'missing C activation witness'
        base,rows=saved['default','B']
        def mutate(name,change):
            ev=copy.deepcopy(base);change(ev)
            (out/(name+'.counterexample.json')).write_text(json.dumps(ev,indent=2)+'\n')
            try:audit(f,b,ev,rows)
            except AssertionError as exc:summary['mutations'][name]=str(exc)
            else:raise AssertionError('undetected mutation '+name)
        def first(ev,k):return next(x for x in ev if x['event']==k)
        mutate('early-score',lambda ev:first(ev,'score_start').update(start=0))
        mutate('B-eager-leak',lambda ev:first(ev,'activate').update(reason='eager'))
        mutate('wrong-page-address',lambda ev:first(ev,'issue').update(address=999))
        mutate('wrong-payload',lambda ev:first(ev,'visible').update(sha256='0'*64))
        mutate('dropped-neighbor',lambda ev:first(ev,'score')['scores'][0].__setitem__(2,[]))
        mutate('wrong-distance',lambda ev:first(ev,'score')['scores'][0].__setitem__(1,-1))
        mutate('missing-bytes',lambda ev:ev[-1].update(delivered_bytes=0))
        mutate('budget-undercharge',lambda ev:first(ev,'budget').update(used=0))
        mutate('read-budget-overrun',lambda ev:ev[0].update(max_reads=0))
        mutate('score-budget-overrun',lambda ev:ev[0].update(max_scores=0))
        mutate('capacity-overrun',lambda ev:ev[0].update(slots=0))
        mutate('premature-stop',lambda ev:first(ev,'query_done').update(ids=[]))
        mutate('duplicate-completion',lambda ev:ev.insert(next(i for i,x in enumerate(ev) if x['event']=='complete')+1,copy.deepcopy(first(ev,'complete'))))
        mutate('missing-drain',lambda ev:ev.pop())
        summary['status']='PASS'
    except Exception:
        summary['status']='FAIL';summary['error']=traceback.format_exc();raise
    finally:
        summary['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(__file__).parent.glob('*') if p.suffix in ('.py','.cpp')}
        summary['base_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({'output':str(out),'status':summary['status'],'cases':len(summary['cases']),'negative_tests':len(summary['mutations'])}))
if __name__=='__main__':main()
