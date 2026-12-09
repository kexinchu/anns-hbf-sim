from pathlib import Path
import json,subprocess,sys
p=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/a');out=p/'followup';rows=[]
sc=json.loads((p/'endpoints-v2/tune-pq128-i32-stream-cache-1/config.json').read_text());cache=sc['store']['cache_pages']-131072-16384
specs=[('tune128-persistent-fused',p/'bench_persistent.py','pq128-fixed',2048,32,'fused',256,256,p/'rank128-r2048-tune256.npy',cache,0),('test256-r64-cap1',p/'bench_supply.py','pq256-fixed-v2',64,128,'stream',512,4096,p/'rank256-r64.npy',-1,1)]
for name,script,idx,R,inner,fine,start,count,rank,cache,cap in specs:
 dest=out/name;assert not dest.exists();args=[sys.executable,str(script),'--index',str(p/'shared'/idx/'index.bin'),'--shared',str(p/'shared/pq64'),'--rank',str(rank),'--out',str(dest),'--mode','candidate','--nprobe','1408','--r',str(R),'--batch','128','--internal-batch',str(inner),'--lut','float16','--refine',fine,'--start',str(start),'--count',str(count),'--repeats','2','--cache-pages',str(cache),'--reserve-mib','128','--prefault-host','--visible-gbps',str(cap)]
 print('RUN',name,flush=True)
 with (out/(name+'.log')).open('w') as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 rec=dict(name=name,returncode=r.returncode,path=str(dest),args=args)
 if r.returncode==0:rec['summary']=json.loads((dest/'summary.json').read_text())
 else:rec['error_tail']=(out/(name+'.log')).read_text()[-2000:]
 rows.append(rec);(out/'close_controls.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rec),flush=True)
