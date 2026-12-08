"""Replay frozen external page arrivals; compare complete HBF/HBM event digests."""
import argparse,json,os,pathlib,subprocess,time
ap=argparse.ArgumentParser();ap.add_argument('--trace',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('servers',nargs='+');a=ap.parse_args()
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
rows=[json.loads(x) for x in open(a.trace)];rows=rows[:a.limit] if a.limit else rows
reports=[];reference=None;digest=None
for i,server in enumerate(a.servers):
 target=out/f'events-{i}.txt';err=(out/f'stderr-{i}.txt').open('w')
 t=time.perf_counter();p=subprocess.Popen([server,'156250','8'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env={**os.environ,'PAGE_TRACE':str(target)})
 assert p.stdout.readline().strip()=='READY 156250 8';setup=time.perf_counter()-t
 replies=[];samples=[]
 for row in rows:
  t=time.perf_counter();p.stdin.write(' '.join(map(str,row['pages']))+'\n');p.stdin.flush();reply=p.stdout.readline().strip();samples.append(time.perf_counter()-t)
  assert reply==f"DONE {row['model_complete_ps']} {len(row['pages'])}",(server,reply,row)
  replies.append(reply)
 p.stdin.write('QUIT\n');p.stdin.flush();p.stdin.close();assert p.wait(timeout=30)==0;err.close()
 actual=target.read_bytes()
 if reference is None:reference=replies;digest=actual
 else:assert replies==reference and actual==digest,'ordered event differential failed'
 reports.append({'server':server,'setup_seconds':setup,'batch_seconds':samples,'query_seconds':sum(samples),'batches':len(rows)})
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(server,sum(samples),flush=True)
print('PASS frozen timestamps, completions, HBF events and HBM bursts')
