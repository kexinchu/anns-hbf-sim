import json
from run_causal import R,load,layouts,evaluate,save
q=load('validation');out={}
for layout,(p,b) in layouts().items():
    out[layout]={'screen64':{}}
    for weight in [.05,.25,1.]:
        for budget in [32,64,128]:
            spec=dict(policy='graph_idle',budget=budget,frontier_weight=weight)
            key=f'w{weight}_b{budget}'
            result=evaluate(q[:64],p,b,spec)
            out[layout]['screen64'][key]=result
            print(layout,key,result['summary']['time_us'],flush=True)
            save('graph_idle_validation.json',out)
    best=min(out[layout]['screen64'],key=lambda k:out[layout]['screen64'][k]['summary']['time_us'])
    out[layout]['best_screen_key']=best
    out[layout]['full256']=evaluate(q,p,b,out[layout]['screen64'][best]['spec'])
    save('graph_idle_validation.json',out)
    print('FULL',layout,best,out[layout]['full256']['summary']['time_us'],flush=True)
