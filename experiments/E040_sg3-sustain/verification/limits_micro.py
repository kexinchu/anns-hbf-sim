"""Independent closed-form and trace checks, no throughput benchmarking."""
import argparse, json, struct, subprocess
from pathlib import Path
from baseline import digest, rows, ROOT, BASE, HERE
RAW = HERE.parent/'results/limits-001/raw'
G = 524_288


def command(exe, folder, pages, spec, strict, tr=2, neg=False):
    folder.mkdir()
    (folder/'fees.csv').write_bytes((BASE/'raw/input/fees.csv').read_bytes())
    (folder/'commands0.bin').write_bytes(b''.join(struct.pack('<4I', p//16*64, G-i-1, 64+p%16, 1) for i,p in enumerate(pages)))
    args=list(map(str,[exe,'--limits',*spec,'--gpu-sq',folder,0,tr,strict,folder/'result',len(pages)]))
    result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    record = dict(args=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    (folder/'receipt.json').write_text(json.dumps(record,indent=2))
    assert result.returncode==(1 if neg else 0),record
    if neg:
        assert not (folder/'result/stats.json').exists()
        return result.stderr.strip()


def peak(times, width):
    # Upper ends increase. Drop samples that are outside [t-width+1,t].
    start = best = 0
    for end, t in enumerate(times):
        while times[start] <= t - width:
            start += 1
        best=max(best,end-start+1)
    return best


def trial(exe,folder,pages,parallel,issue,sink,tr,closed=False):
    command(exe,folder,pages,(parallel,issue,sink,1000),int(parallel==1),tr)
    out=folder/'result'
    f=rows(folder/'fees.csv')[0]
    t0=f['front_ticks']+f['publish_ticks']
    m=json.loads((out/'stats.json').read_text())
    assert m['drained'] and m['delivered']==len(pages)==m['senses']
    assert m['rx_ticks']==sink*len(pages) and m['cache_hits']==0
    trace=rows(out/'trace.csv')
    assert len(trace)==len(pages)<20000
    offers=[t0+i*3*issue for i in range(len(pages))]
    acks=[]
    order=[i for (i,) in struct.iter_unpack('<I',(out/'ack.u32').read_bytes())]
    assert sorted(order)==list(range(len(pages)))
    assert order==[r['id']-1 for r in trace]
    last={}
    for row in trace:
        i=row['id']-1
        p=pages[i]
        assert row['page']==p and row['offer']==(offers[i]+2)//3
        if closed:
            # 50 ns between commands exceeds the 32 ns Core and 21.334 ns link.
            # One channel and bank, sequential plane index, all cold.
            a=row['offer']+23063
            key=(p//256)%parallel
            s=max(a,last.get(key,0))
            last[key]=fin=s+tr*1_000_000+34_000
            values=dict(handoff=row['offer'], accepted=a, sense=s, media=s+tr*1_000_000, finish=fin,
                        decode=fin+100_000,egress=fin+100_000,response=fin+100_000,done=fin+124_334)
            assert values.items()<=row.items(),(i,values,row)
        assert row['finish']-row['sense']>=tr*1_000_000+34_000
        ack=max(acks[-1] if acks else 0,row['done']*3)+sink
        acks.append(ack)
    assert m['wall_ticks']==acks[-1]
    for events,name in ((offers,'issue'),(acks,'ack')):
        for us in (1,10):
            assert m[f'{name}_{us}us']==peak(events,us*3_000_000)
    if closed:assert m['peak_arb']==parallel
    return dict(spec=[parallel,issue,sink,tr],n=len(pages),closed_form=closed,peak_arb=m['peak_arb'],
                issue_1us=m['issue_1us'], ack_1us=m['ack_1us'],issue_10us=m['issue_10us'],ack_10us=m['ack_10us'])


def main(out,exe):
    out.mkdir()
    positive=[]
    for k in (1,2,4,8):
        for tr in (2,3,4):
            test=out/f'banks-{k}-{tr}'
            positive.append(trial(exe,test,[i*256 for i in range(16)],k,50_000,4096,tr,True))
    for k,issue,sink in [(8,1000,4096),(4,1500,4096),(2,2000,4916),(1,1000,4916)]:
        positive.append(trial(exe,out/f'burst-{k}',list(range(12001)),k,issue,sink,2))
    neg={}
    cases=[(0,0),(0,3),(0,16),(1,0),(1,-1),(1,'1e3'),(1,1000001),(2,4095),(2,4096001),
           (3,2001),(3,0),(1,4294967296),(0,1),(0,8)]
    for j,(i,v) in enumerate(cases):
        cfg=[8,1000,4096,1000]
        cfg[i]=v
        neg[str(j)]=command(exe,out/f'bad-{j}',[0],cfg,int(j==len(cases)-1),neg=True)
    data=dict(binary_sha256=digest(exe),cases=positive,negative=neg)
    (out/'review.json').write_text(json.dumps(data,indent=2))
    print('closed',len(positive)-4,'burst',len(positive[-4:]),'negative',len(neg))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--exe',type=Path,default=RAW/'anns_sg3_replay')
    opt=ap.parse_args()
    if not __debug__ or Path(opt.name).name!=opt.name:raise SystemExit(1)
    main(HERE/opt.name,opt.exe.resolve())
