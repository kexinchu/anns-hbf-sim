"""Check optional SG3 parameters against complete detailed-path traces."""
import json
import subprocess
import sys


def run(exe, pages, reject=False, **kw):
    options = dict(channels=1, dies=4, banks=32, blocks=256, require_32g=1, planes=8,
                   mocs=4096, mocs_supported=4096, port_ids=128, qd=128, mode='burst',
                   burst_cap=1, tr_ps=2_000_000, cores=2, core_bytes_ns=128, sk_stages=1,
                   link_rate=192)
    options.update(kw)
    flags = [str(v) for k, n in options.items() for v in ('--'+k.replace('_','-'),n)]
    data = ''.join(f'{p} 0 64\n' if isinstance(p,int) else p+'\n' for p in pages)
    result = subprocess.run([exe,*flags],input=data,capture_output=True,text=True,timeout=20)
    if reject:
        assert result.returncode==1 and result.stderr.startswith('hbf_detailed_read:'),result
        return
    assert result.returncode==0,result.stderr
    rows = [json.loads(s) for s in result.stdout.splitlines()]
    c,end = rows[0],rows[-1]
    assert c['capacity_bytes']==32*2**30 and end['drained']
    assert end['last_response_ps']==end['elapsed_ps'] and end['requests']==len(pages)
    assert end['peak_port']<=options['port_ids'] and end['peak_accepted']<=options['mocs']
    if c['summary_only']:
        assert len(rows)==2
        return c,end,[]
    decode = {}
    core = {}
    beats = {}
    ordered = {}
    for ev in rows[1:-1]:
        k,t = ev['kind'],ev['at_ps']
        i = ev.get('attempt')
        if k=='sense-issue':
            b=ev['die'], ev['bank']%4 if c['serial_bank'] else ev['bank']
            assert b not in ordered
            ordered[b]=ev['ticket']
        if k=='sense-finish':
            b=ev['die'], ev['bank']%4 if c['serial_bank'] else ev['bank']
            assert ordered.pop(b)==ev['ticket']
            assert t==core.pop(ev['ticket'])+c['core_propagation_ps']
        if k=='core':
            core[ev['ticket']]=ev['end_ps']
            assert ev['end_ps']-ev['start_ps']==4096000//128
        if k=='decode-start':
            assert i not in decode
            decode[i]=t
        if k=='decode-ready':
            assert t-decode.pop(i)==100000
        if k=='response-issue':
            assert i not in decode
            beats[i]=[t,0]
        if k=='beat':
            start,n=beats[i]
            assert ev['index']==n
            assert t==start+3000+((n+1)*64000+c['link_rate']-1)//c['link_rate']
            beats[i][1]+=1
        if k=='delivered':
            assert beats.pop(i)[1]==64
    assert not (decode or core or ordered or beats)
    return c,end,rows


def profile_contract(exe):
    profile=['--profile','sk-hynix-3tb']
    def collect(data,flags,reject=False):
        result=subprocess.run([exe,*flags],input=data,capture_output=True,text=True,timeout=20)
        if reject:
            assert result.returncode==1 and result.stderr.startswith('hbf_detailed_read:'),result
            return
        assert result.returncode==0,result.stderr
        return list(map(json.loads,result.stdout.splitlines()))

    # Use literal per-die bank-first vectors and a separate row boundary.
    physical=[0,32,64,96,1,33,65,97,2,34,66,98,3,35,67,99]
    addresses=[(x,physical[x%16]+4*(x//16%8)+128*(x//128)) for x in range(129)]
    data=''.join(f'{x*16+x%16} 15 1\n' for x,_ in addresses)
    log=collect(data,profile+['--preloaded','1','--anns-dlu','1'])
    cfg=log[0]
    defaults=dict(profile='sk-hynix-3tb',mode='burst',channels=16,dies=4,banks=32,planes=8,
                  blocks=256,cores=2,core_bytes_ns=128,capacity_bytes=512<<30,port_ids=128,
                  link_rate=192,sk_stages=1,tr_ps=2_000_000,mocs=4096,mocs_supported=4096,
                  burst_cap=1,qd=20000,preloaded=1,initialized_pages=0,anns_dlu=1)
    assert all(cfg[k]==v for k,v in defaults.items())
    assert [(x['logical_page'],x['page']) for x in log if x['kind']=='submit']==[
        (x*16+x%16,p*16+x%16) for x,p in addresses]
    assert log[-1]['senses']==129 and log[-1]['core_busy_ps']==129*32000

    def events(rows):
        # Driver IDs advance during initial writes. Compare every measured
        # event after removing just these uniform, pre-measurement offsets.
        first={k:min(x[k] for x in rows if k in x) for k in ('ticket','attempt') if any(k in x for x in rows)}
        return [{k:v-first.get(k,0) for k,v in x.items() if k!='kind'} | {'kind':x['kind']} for x in rows[1:]]

    sample='0 16 48\n256 0 64\n16 8 1\n257 63 1\n2048 0 2\n0 0 64\n'
    for flags in ([],['--serial-bank','1'],['--mode','split'],['--warm','1']):
        common=['--qd','3','--tr-ps','3000000',*profile,'--anns-dlu','1',*flags]
        ordered=collect(sample,common)
        image=collect(sample,common+['--preloaded','1'])
        assert ordered[0]['initialized_pages']>0 and image[0]['initialized_pages']==0
        assert image[0]['qd']==3 and image[0]['tr_ps']==3_000_000
        assert events(ordered)==events(image)
    boundary=collect('134217727 63 1\n',profile+['--anns-dlu','1','--preloaded','1'])
    assert [x['token'] for x in boundary if x['kind']=='beat']==[1<<33]
    for flags in (profile,['--preloaded','2'],['--anns-dlu','2'],['--blocks','128'],['--require-32g','0']):
        collect('0 0 1\n',profile+flags,True)
    collect('0 0 1\n',['--profile','unknown'],True)
    collect('0 0 1\n',['--anns-dlu','1'],True)
    for bad in ('134217728 0 1\n','0 63 2\n'):
        collect(bad,profile+['--anns-dlu','1','--preloaded','1'],True)
    print('SG3 preset, row and capacity boundaries, immutable NAND image equivalence and 9 rejections passed')


def main(exe):
    a,x,_=run(exe,list(range(0,32,4)))
    b,y,_=run(exe,list(range(0,32,4)),serial_bank=1)
    assert a['cache_bytes']==b['cache_bytes']==2**20
    assert a['arbitration_banks']==128 and b['arbitration_banks']==16
    assert (x['peak_sensing'],y['peak_sensing'])==(8,1) and x['elapsed_ps']<y['elapsed_ps']
    _,plain,_=run(exe,[0])
    assert plain['elapsed_ps']==2_181_397
    _,hot,_=run(exe,[0]*10,warm=1)
    assert hot['cache_hits']==10 and hot['senses']==hot['core_busy_ps']==0
    _,ordered,_=run(exe,[0,1,2,3,4,5],port_ids=2)
    assert ordered['peak_port']==2
    _,low,_=run(exe,[0],link_rate=188)
    assert low['elapsed_ps']-plain['elapsed_ps']==21788-21334
    _,timed,t=run(exe,['0 0 64 0','32 0 64 50000000'],timed=1)
    assert [v['at_ps'] for v in t if v['kind']=='handoff']==[0,50000000]
    _,paced,_=run(exe,[0,32],pace_ps=50000000,summary_only=1)
    assert timed==paced
    _,closed,t=run(exe,[0,32,1,33],producer_stride=1,qd=2)
    arrival={v['id']:v['at_ps'] for v in t if v['kind']=='submit'}
    done={v['id']:v['at_ps'] for v in t if v['kind']=='complete'}
    assert arrival[3]==done[1] and arrival[4]==done[2] and closed['peak_qd']==2
    bad = [([0],dict(planes=3)),([0],dict(blocks=512)),([0],dict(link_rate=191)),
           ([0],dict(port_ids=16385)),([0],dict(serial_bank=2)),([0],dict(warm=2)),
           ([0],dict(timed=1)),([0],dict(timed=1,pace_ps=5)),([0],dict(producer_stride=1,pace_ps=1)),
           (['0 0 1 10','1 0 1 9'],dict(timed=1)),([0,128,256],dict(warm=1))]
    for pages,kw in bad:
        run(exe,pages,reject=True,**kw)
    print('SG3 capacity, plane order, separate port credit, pipelined ECC, warm, timed, closed and 11 rejections passed')
    profile_contract(exe)


if __name__=='__main__':
    main(sys.argv[1])
