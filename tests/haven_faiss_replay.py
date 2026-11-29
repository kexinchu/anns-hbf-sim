"""Replay actual saved Faiss candidate IDs through another EventLab build, stdlib only."""
import gzip,json,pathlib,subprocess,sys
from haven_payload_oracle import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());source=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
base=gzip.decompress((source/'base.u8.gz').read_bytes());queries=gzip.decompress((source/'queries.u8.gz').read_bytes());assert len(base)==1024*128 and len(queries)==2*128
(out/'base.bin').write_bytes(base);(out/'queries.bin').write_bytes(queries)
passed=0
for probe in [1,4]:
 raw=(source/f'nprobe-{probe}.input').read_text();jobs=[list(map(int,row.split())) for row in raw.splitlines()]
 assert len(jobs)==2 and all(len(row)==32 and len(set(row))==32 and all(0<=i<1024 for i in row) for row in jobs)
 refs=[{i:sum((base[i*128+x]-queries[j*128+x])**2 for x in range(128)) for i in row} for j,row in enumerate(jobs)]
 r=subprocess.run([exe,'2','4','10000','u8-128',str(out/'base.bin'),str(out/'queries.bin'),'--per-job-queries'],input=raw,text=True,capture_output=True,timeout=180)
 (out/f'{probe}.stdout').write_text(r.stdout);(out/f'{probe}.stderr').write_text(r.stderr);assert r.returncode==0,r.stderr
 audit([json.loads(l) for l in r.stdout.splitlines()],jobs,128,1,reference_scores=refs);passed+=1
print(json.dumps(dict(saved_faiss_candidate_cases=passed,fresh_faiss_training=False,exact=True,performance_ready=False)))
