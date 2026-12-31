"""Exercise public SG3 block boundaries, wire errors and EventLab parity."""
from pathlib import Path
import csv,json,struct,subprocess,sys,tempfile

sim,rolling,detail=map(Path,sys.argv[1:4])
root=Path(__file__).resolve().parents[1]

def call(args,trace='',ok=True):
    r=subprocess.run(list(map(str,args)),input=trace,capture_output=True,text=True,timeout=40)
    assert (r.returncode==0)==ok,(args,r.stderr)
    return r.stdout

def run():
    pages=[0,15,16,255,256,257,2047,2048,65535,65536,524288,2**27-1,0]
    for strict in (0,1):
        for tr in (2,3,4):
            ticks=[3*i+1 for i in range(len(pages))]
            a=call([rolling,'--sg3-read-only',tr,strict],
                   ''.join(f'{p%16} {p//16*64} {t}\n' for p,t in zip(pages,ticks)))
            b=call([detail,'--profile','sk-hynix-3tb','--anns-dlu',1,'--preloaded',1,
                    '--timed',1,'--tr-ps',tr*10**6,'--serial-bank',strict],
                   ''.join(f'{p} 0 64 {(t+2)//3}\n' for p,t in zip(pages,ticks)))
            assert a==b
            summary=json.loads(a.splitlines()[-1])
            assert summary['drained'] and summary['beats']==64*len(pages)
    for text in ('16 0 0','0 1 0','0 536870912 0','1 0 -1','2 0 10\n3 0 1','0 0 0 extra'):
        call([rolling,'--sg3-read-only',2,0],text,False)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        with (path/'fees.csv').open('w') as f:
            print('rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks',file=f)
            for i in range(32):
                n=524288 if i%2==0 else (11559448-16*524288)//16+(i//2<8)
                print(f'0,{i//2},{i%2},{n},1,1,1,1,1',file=f)
        good=[(p//16*64,i+100,64+p%16,1) for i,p in enumerate(pages)]
        def test(name,cmd,ok):
            (path/'commands0.bin').write_bytes(b''.join(struct.pack('<4I',*x) for x in cmd))
            call([sim,'--gpu-sq',path,0,2,0,path/name,len(pages)],ok=ok)
        test('valid',good,True)
        for i,bad in enumerate([(0,100,64,1),(1,101,64,1),(0,101,64,2),(0,101,48,1),
                                (0,524288,64,1),(1<<29,101,64,1)]):
            test('bad'+str(i),good[:1]+[bad]+good[2:],False)
        test('truncated',good[:-1],False)
        head,*rows=(path/'fees.csv').read_text().splitlines()
        for idx,(label,extra) in enumerate([(',publish_tick',',1'),('',',1'),(',publish_ticks',''),(',publish_ticks',',0')]):
            (path/'fees.csv').write_text('\n'.join([head+label]+[row+extra for row in rows])+'\n')
            test('fees'+str(idx),good,False)
        (path/'fees.csv').write_text('\n'.join([head+',publish_ticks']+[row+',6000' for row in rows])+'\n')
        test('measured',good,True)
        # Grouping limits must not alter geometry or rename a plane as a bank.
        for parallel in (1,2,4,8):
            folder=path/f'limits-{parallel}'
            call([sim,'--limits',parallel,1500,4916,1000,'--gpu-sq',path,0,2,int(parallel==1),folder,len(pages)])
            stats=json.loads((folder/'stats.json').read_text())
            assert stats['parallel']==parallel and stats['rx_ticks']==4916*len(pages)
            assert stats['drained'] and stats['issue_1us']==len(pages)
            with (folder/'trace.csv').open() as f:
                trace=sorted(csv.DictReader(f),key=lambda x:int(x['id']))
                assert [int(r['page']) for r in trace]==pages
                assert all(int(y['offer'])-int(x['offer'])==1500 for x,y in zip(trace,trace[1:]))
        for args in [(0,1000,4096,1000),(3,1000,4096,1000),(1,1000,4096,1000),
                     (8,0,4096,1000),(8,1000,4095,1000),(8,1000,4096,'-1')]:
            call([sim,'--limits',*args,'--gpu-sq',path,0,2,0,path/'bad_limits',len(pages)],ok=False)
        with (path/'measured/groups.csv').open() as f:assert int(next(csv.DictReader(f))['first'])==6001
        assert sorted(struct.unpack('<13I',(path/'valid/ack.u32').read_bytes()))==list(range(13))
if __name__=='__main__':run()
