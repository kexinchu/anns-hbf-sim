from pathlib import Path
s=Path('run.py').read_text().split('# Warm compilation')[0]
s=s.replace("code=Path('kernels.cu').read_text()","code=Path('kernels.cu').read_text()+'\\nFUSED(64)\\n'")
exec(s)
func['fused64']=mod.get_function('fused64');rr=[];ref=None
for method in ['cublas','fused32','fused64']:
 ans,r=run(q,method)
 if ref is None:ref=ans.copy()
 assert all(set(a)==set(b) for a,b in zip(ans,ref))
for rep in range(3):
 for method in (['cublas','fused32','fused64'] if rep%2==0 else ['fused64','fused32','cublas']):
  ans,r=run(q,method);assert all(set(a)==set(b) for a,b in zip(ans,ref));r.update(method=method,repeat=rep);rr.append(r);print(method,r['wall_ms'],flush=True)
Path('tile64_control.json').write_text(json.dumps(dict(rows=rr,scope='B2048 resident paired control; all top10 sets identical; same queries/index/budget'),indent=2))
