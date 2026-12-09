from pathlib import Path
import csv, os, subprocess, struct, json, math, resource
root=Path.home()/'hbf-anns-gate1-20261112'
data=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105')
out=Path(__file__).resolve().parent
os.chdir(out)
r=list(csv.DictReader((root/'replay-async-0-queries.csv').open()))
assert [int(v['qid']) for v in r]==list(range(1024))
a=[float(v['arrival_s']) for v in r]
Path('arrivals').write_text(''.join(f'{v-a[0]:.12f}\n' for v in a))
def matrix(p):
    blob=p.read_bytes()
    n,k=struct.unpack_from('<II',blob)
    return list(struct.iter_unpack('<'+'I'*k,blob[8:]))
truth=matrix(data/'data/test-gt.bin')
for repeat in range(2):
    for rate in [2048,512,128]:
        for bit in ((4,7) if repeat==0 else (7,4)):
            tag=f'b{bit}-r{rate}-t{repeat}'
            width=16 if bit==4 else 10
            cmd=['./paired','rabitq',str(Path.home()/'anns-gpu-strong-20261106/libcuvs_bridge.so'),str(root/f'rabitq{bit}.cuvs'),'-',str(data/'data/test.fbin'),str(data/'exact.f32'),str(width),'128','4','256',str(rate),'0','1024','0','128','0',tag,'arrivals']
            with open(tag+'.log','w') as log:
                p=subprocess.run(cmd,stdout=log,stderr=log,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','GPU_ALLOW_PROFILER_READS':'1'})
            if p.returncode:raise RuntimeError(Path(tag+'.log').read_text())
            rows=list(csv.DictReader(open(tag+'-queries.csv')))
            ans=matrix(Path(tag+'_ids.bin'))
            assert len(rows)==len(ans)==len(truth)==1024 and all(len(set(v))==10 for v in ans)
            recall=sum(len(set(u)&set(v[:10])) for u,v in zip(ans,truth))/(1024*10)
            t=[float(v['response_ms']) for v in rows]
            wall=max(float(v['completion_s']) for v in rows)-float(rows[0]['arrival_s'])
            print(json.dumps(dict(tag=tag,bit=bit,offered=rate,repeat=repeat,completed=1024/wall,recall=recall,p99=sorted(t)[math.ceil(.99*1024)-1],first_batch_ms=float(rows[0]['nav_batch_ms']),reads=sum(int(v['reads']) for v in rows))),flush=True)
