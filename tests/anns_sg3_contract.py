"""Regression for the single-page EventLab specialization, no external trace needed."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def test(directory, replay, detailed):
    # Synthetic group ledger with the supported shape. Only the first
    # publication is used by prefix diagnostics (there is no GPU scoring).
    fees = ['rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks']
    for i in range(16):
        fees += [f'0,{i},0,524288,52,1,1,1,1', f'0,{i},1,198177,0,1,1,1,1']
    # 11,559,448 total.
    fees[-1] = '0,15,1,198185,0,1,1,1,1'
    (directory/'fees.csv').write_text('\n'.join(fees)+'\n')
    pages = [0, 256, 2048, 0, 256, (1<<27)-1] + [16*i+1 for i in range(145)]
    src = directory/'pages0.u32'
    src.write_bytes(struct.pack(f'<{len(pages)}I', *pages))
    def run(tr, strict, out, count, reject=False):
        p = subprocess.run([replay,directory,'0',str(tr),str(strict),out,str(count)],
                           capture_output=True, text=True, timeout=30)
        assert p.returncode == int(reject), p.stderr

    for tr in (2,3,4):
        for strict in (0,1):
            out = directory/f'{tr}-{strict}'
            run(tr,strict,out,len(pages))
            stats = json.loads((out/'stats.json').read_bytes())
            assert stats['peak_ingress']==16 and stats['peak_port']==128
            assert stats['drained'] and stats['cache_hits']>=2
            with (out/'trace.csv').open() as f:
                rows = sorted(({k:int(v) for k,v in r.items()} for r in csv.DictReader(f)),key=lambda r:r['id'])
            assert [r['page'] for r in rows] == pages
            assert [r['offer'] for r in rows] == [18+1000*i for i in range(len(rows))]
            assert rows[1]['sense'] == (rows[0]['finish'] if strict else rows[1]['accepted'])
            data = ''.join(f"{r['page']} 0 64 {r['offer']}\n" for r in rows)
            ref = subprocess.check_output([detailed,'--profile','sk-hynix-3tb','--preloaded','1','--anns-dlu','1',
                    '--timed','1','--tr-ps',str(tr*10**6),'--serial-bank',str(strict)],
                    input=data,text=True,timeout=30)
            records = list(map(json.loads,ref.splitlines()))
            assert {r['id']:r['at_ps'] for r in records if r['kind']=='complete'} == {r['id']:r['done'] for r in rows}
            for key in ('cache_hits','senses','peak_port','peak_accepted','core_wait_ps','core_busy_ps','link_busy_ps'):
                assert records[-1][key]==stats[key], key
            tail = 0
            for t in sorted(r['done'] for r in rows):
                tail = max(tail,t*3)+4096
            assert tail==stats['wall_ticks']
    old = (out/'stats.json').read_bytes()
    run(2,0,out,1,True)
    assert (out/'stats.json').read_bytes()==old
    for i,(tr,strict,n) in enumerate([(1,0,1),(5,0,1),(2,2,1),(2,0,0),(2,0,len(pages)+1)]):
        run(tr,strict,directory/f'rejected-{i}',n,True)
    src.write_bytes(struct.pack('<I',1<<27))
    run(2,0,directory/'bad-dlu',1,True)


with tempfile.TemporaryDirectory() as temp:
    test(Path(temp), *sys.argv[1:])
