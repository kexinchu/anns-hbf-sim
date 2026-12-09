from pathlib import Path
s=Path('run.py').read_text().split('# Warm compilation')[0]
s=s.replace("code=Path('kernels.cu').read_text()","code=Path('kernels.cu').read_text().replace('__global__ void fused##M','__global__ __launch_bounds__(256,3) void fused##M')")
exec(s)
func['fused32'].preferred_shared_memory_carveout=100
print('attributes',func['fused32'].attributes,flush=True)
rr=[];ref=None
for method in ['cublas','fused32']:
 ans,r=run(q,method)
 if ref is None:ref=ans.copy()
 assert all(set(a)==set(b) for a,b in zip(ans,ref))
for rep in range(3):
 for method in (['cublas','fused32'] if rep%2==0 else ['fused32','cublas']):
  ans,r=run(q,method);assert all(set(a)==set(b) for a,b in zip(ans,ref));r.update(method=method,repeat=rep);rr.append(r);print(method,r['wall_ms'],flush=True)
Path('occupancy_control.json').write_text(json.dumps(dict(rows=rr,attributes=func['fused32'].attributes,scope='B2048 FP32; launch_bounds min3blocks and shared carveout100; paired full query endpoint'),indent=2))
