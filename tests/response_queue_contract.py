import copy,gzip,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'tests'))
from response_queue_reference import predict
from turnover_events_contract import check
# Accepted priority differs from readiness FIFO: 2 holds the server, then 0 must
# precede 1 even though 1 became ready earlier. Two channels are independent.
rows=[]
for i in range(3):rows.append({'action':'accepted','channel':0,'id':i,'ps':0})
rows += [{'action':'egress-ready','channel':0,'id':i,'ps':t} for i,t in ((2,0),(1,1),(0,2))]
rows += [{'action':'response-issue','channel':0,'id':i,'ps':t} for i,t in ((2,0),(0,10),(1,20))]
rows += [{'action':a,'channel':1,'id':0,'ps':0} for a in ('accepted','egress-ready','response-issue')]
rows.sort(key=lambda r:r['ps'])
assert predict(rows,10)=={0:[(0,2),(10,0),(20,1)],1:[(0,0)]}
bad=copy.deepcopy(rows);issued=[r for r in bad if r['action']=='response-issue' and r['channel']==0];issued[1]['id'],issued[2]['id']=issued[2]['id'],issued[1]['id']
try:predict(bad,10)
except AssertionError:pass
else:raise AssertionError('readiness FIFO accepted instead of accepted-order priority')
count=0
for mode in ('service-v2','payload-v3'):
 for size in (256,4096):
    rows=[json.loads(l) for l in gzip.open(ROOT/f'calibration/turnover-events-v1/{mode}-{size}.events.jsonl.gz','rt')]
    serial=((64 if mode=='payload-v3' else 80)*1000+93)//94
    count+=sum(map(len,predict(rows,serial).values()))
    # Delay the globally last service by 1ps and its delivery by the same amount.
    # Preserve all service durations and sorting: the older interval oracle PASSES.
    bad=copy.deepcopy(rows);last=max((r for r in bad if r['action']=='response-issue'),key=lambda r:r['ps'])
    key=last['channel'],last['id']
    for r in bad:
        if (r['channel'],r['id'])==key and r['action'] in ('response-issue','delivered'):r['ps']+=1
    bad.sort(key=lambda r:r['ps'])
    check(bad,size,mode,32)
    try:predict(bad,serial)
    except AssertionError:pass
    else:raise AssertionError('idle bubble accepted')
print(f'PASS: accepted-order hand oracle; {count} command predictions; 4 idle bubbles missed by old oracle rejected; priority mutation rejected')

# Later same-time readiness is causally after arbitration, not a candidate yet.
# Identity 0 has higher priority but becomes ready AFTER identity 1 issues.
tie=[{'action':'accepted','channel':0,'id':i,'ps':0} for i in (0,1)]
tie += [{'action':'egress-ready','channel':0,'id':1,'ps':0},
        {'action':'response-issue','channel':0,'id':1,'ps':0},
        {'action':'egress-ready','channel':0,'id':0,'ps':0},
        {'action':'response-issue','channel':0,'id':0,'ps':10}]
assert predict(tie,10)=={0:[(0,1),(10,0)]}
bad=copy.deepcopy(tie);bad[3],bad[4]=bad[4],bad[3]
try:predict(bad,10)
except AssertionError:pass
else:raise AssertionError('same-tick priority inversion accepted')
print('PASS: causal same-time arrival; reordered readiness/issue negative rejected')
