import os,json,numpy as np,cupy as cp
if os.environ.get('PAD8')=='1':import search_tensor as s
else:import search as s
name='pad8' if os.environ.get('PAD8')=='1' else 'm1';q=np.load(s.P/'queries.npy');s.run(q[:8],L=32,W=8,mode='blockpq',r=1);rows=[]
for repeat in range(3):
 a,z=s.run(q[:64],L=1024,W=8,mode='blockpq',r=1);z.pop('phases');rows.append(z);np.save(s.P/f'ablation_{name}_answers.npy',a)
(s.P/f'ablation_{name}.json').write_text(json.dumps(rows));print(name,[x['gpu_distance_ms'] for x in rows],[x['gpu_gather_ms'] for x in rows],flush=True)
