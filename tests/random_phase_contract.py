import copy,gzip,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from random_phase_diagnostic import phases,summarize
from random_window_audit import load,page_ownership
# Hand-derived miss at page 0 and a sense-free access at another bank.
rows=[{'kind':'sense','action':'sense-issue','id':1,'bank':0,'page':0,'ps':3},
      {'kind':'sense','action':'sense-finish','id':1,'bank':0,'page':0,'ps':13},
      {'kind':'request','id':10000,'submit_ps':1,'complete_ps':17},
      {'kind':'request','id':10001,'submit_ps':2,'complete_ps':18}]
p=phases(rows,[0,4096],10)
assert p==[{'index':0,'miss':True,'latency_ps':16,'pre_sense_ps':2,'sense_ps':10,'post_sense_ps':4},
           {'index':1,'miss':False,'latency_ps':16}]
# Sense-free does not itself establish a valid cache hit; existing residency
# feasibility audit is required on complete traces.
negatives=[]
for pos,key,value in [(0,'ps',0),(1,'ps',14),(1,'page',1),(0,'page',9),(2,'complete_ps',12),(3,'id',10000)]:
    bad=copy.deepcopy(rows);bad[pos][key]=value;negatives.append(bad)
negatives += [rows[:1]+rows[2:], [rows[1],rows[0]]+rows[2:], rows[:1]+rows]
for bad in negatives:
    try:phases(bad,[0,4096],10)
    except (AssertionError,KeyError):pass
    else:raise AssertionError('corrupt phase accepted')
base=ROOT/'calibration/random-window-v2'
addresses=list(map(int,gzip.open(base/'input.gz','rt').read().split()))
reports=[]
for mode in ('service-v2','payload-v3'):
 for size in (256,4096):
    rows=load(base/f'{mode}-{size}.jsonl.gz');req=[r for r in rows if r['kind']=='request']
    got=phases(rows,addresses)
    independent=page_ownership(rows,addresses,req)
    assert [r['index'] for r in got if not r['miss']]==sorted(x['request_index'] for x in independent['hits'])
    assert sum(r['miss'] for r in got)==rows[-1]['senses']
    assert sum(r['latency_ps'] for r in got)==sum(r['complete_ps']-r['submit_ps'] for r in req)
    reports.append({'mode':mode,'bytes':size,'rounds':summarize(got),'parents_checked':len(got)})
if len(sys.argv)>1:
 pathlib.Path(sys.argv[1]).write_text(json.dumps({'cases':reports,'fit_performed':False,'hardware_calibrated':False,
 'performance_ready':False,'scope':'Submission cohorts; pre/post sense contain multiple stages, not causal queue attribution'},indent=2)+'\n')
print('PASS: hand-derived phases, 9 negatives, 98816 parent ownership/latency differentials')
