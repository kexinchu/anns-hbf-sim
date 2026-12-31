"""Read-only arithmetic over archived detailed simulations. Never generates completion times."""
from collections import Counter
from pathlib import Path
from fractions import Fraction
import argparse
import csv
import gzip
import json
from run import HERE, cases, digest, public, sha, trace

GROUPS=['small','coldpack','contrast','service','media','cube','module','sk','split','cold16','cold32',
        'hot16','hot32','long','threshold']


def checks(raw, key):
    run=json.loads((raw.parent/'run.json').read_text())
    assert run['status']=='completed' and run['exit_code']==0
    assert digest(raw/'hbf_detailed_read')==run['source_versions']['binary']
    for f,ref in run['source_versions']['sha256'].items():
        p=raw/'source'/f
        if not p.exists():
            p=(HERE.parents[1]/f)
            if f.endswith('protocol.md') and digest(p)!=ref:
                p=HERE/'configs/protocol-before-review.md'
        assert digest(p)==ref,(f,ref)
    observed=[json.loads(x) for x in (raw/'cases.jsonl').read_text().splitlines()]
    for item,(name,opt,n,beats,path) in zip(observed,cases(key),strict=True):
        assert name==item['name'] and item['returncode']==0
        source=gzip.decompress((raw/(name+'.tsv.gz')).read_bytes())
        output=gzip.decompress((raw/(name+'.jsonl.gz')).read_bytes())
        assert source==trace(opt,n,beats,path) and sha(source)==item['input_sha256']
        assert sha(output)==item['output_sha256']
        lines=output.splitlines()
        cfg,r=map(json.loads,(lines[0],lines[-1]))
        assert all(cfg[k]==v for k,v in opt.items())
        channels=cfg['channels']
        assert cfg['capacity_bytes']==channels*(32<<30)
        assert cfg['cache_bytes']==channels*cfg['dies']*cfg['banks']*2*4096
        assert cfg['arbitration_banks']==channels*cfg['dies']*cfg['banks']//(cfg['planes'] if cfg['serial_bank'] else 1)
        bytes_=n*beats*64
        assert bytes_==r['useful_bytes']==r['beats']*64 and r['requests']==n
        assert r['drained'] and r['elapsed_ps']==r['last_response_ps']
        assert r['senses']==(0 if path=='warm' else n)
        assert r['cache_hits']+r['senses']==r['commands']==(n if cfg['mode']=='burst' else n*beats)
        assert r['decodes']==cfg['sk_stages']*r['commands']
        assert r['peak_accepted']<=cfg['mocs'] and r['peak_port']<=min(cfg['port_ids'],cfg['mocs'])
        assert r['peak_sensing']<=cfg['arbitration_banks']
        unit=beats*64 if cfg['mode']=='burst' else 64
        transfer=(unit*1000+cfg['link_rate']-1)//cfg['link_rate']
        assert r['link_busy_ps']==transfer*r['commands']
        assert n%channels==0 and r['max_link_ps']==r['link_busy_ps']//channels
        assert r['core_busy_ps']==r['senses']*((4096000+cfg['core_bytes_ns']-1)//cfg['core_bytes_ns'])
        assert r['elapsed_ps']>=r['max_link_ps']
        # Count HBF ReadData512 granules on each independent channel. These
        # are lower bounds from perfect packing, not timestamps or observed flits.
        flits=channels*((r['beats']//channels*14+47)//48)
        if not cfg['summary_only']:
            ev=[json.loads(x) for x in lines[1:-1]]
            counts=Counter(e['kind'] for e in ev)
            assert counts['beat']==counts['sector']==r['beats']
            assert counts['handoff']==counts['accepted']==counts['delivered']==counts['response']==r['commands']
            assert counts['sense-issue']==counts['core']==counts['sense-finish']==r['senses']
            assert counts['decode-start']==counts['decode-ready']==r['decodes']
            assert counts['complete']==counts['submit']==n
            assert max(e['at_ps'] for e in ev if e['kind']=='complete')==r['elapsed_ps']
            by_channel=Counter(e['ch'] for e in ev if e['kind']=='beat')
            assert sum((v*14+47)//48 for v in by_channel.values())==flits
            for e in ev:
                if e['kind']=='handoff' and cfg['pace_ps']:
                    assert e['at_ps']==(e['id']-1)*cfg['pace_ps']
        else:
            assert len(lines)==2
        yield dict(suite=key,name=name,channels=channels,rate=cfg['link_rate'],mode=cfg['mode'],
                   capacity_GiB=cfg['capacity_bytes']//(2**30),cache_B=cfg['cache_bytes'],
                   lanes=cfg['physical_banks'],groups=cfg['arbitration_banks'],tR_ps=cfg['tr_ps'],
                   cores=cfg['cores'],core_GBps=cfg['core_bytes_ns'],port_ids=cfg['port_ids'],mocs=cfg['mocs'],
                   qd=cfg['qd'],warm=cfg['warm'],bytes_each=beats*64,full_events=int(not cfg['summary_only']),
                   **{k:v for k,v in r.items() if k!='kind'},wire_GBps=bytes_*1000/r['elapsed_ps'],
                   array_GBps=r['senses']*4096000/r['elapsed_ps'],minimum_response_flits=flits,
                   fill_plus_idle_ps=r['elapsed_ps']-r['max_link_ps'],
                   mean_core_wait_ns=r['core_wait_ps']/max(1,r['senses'])/1000)


def write(path,rows):
    with path.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def compare(store,directory):
    service=[]
    published={r['name']:r for r in public('external_summary')}
    for r in published.values():
        name=r['name']
        trial=store['service',name]
        assert trial['requests']==int(r['requests']) and trial['useful_bytes']==int(r['payload_bytes'])
        x=trial['elapsed_ps']
        h=float(r['hbf_span_ns'])*1000
        m=float(r['mqsim_span_ns'])*1000
        refs=[f"c{r['channels']}_t{t}_{r['arrival']}" for t in (1,15)]
        a,b=[store['service',k]['elapsed_ps'] for k in refs]
        expected=14000000*(64//int(r['channels']) if r['arrival']=='burst' else 1)
        def delta(metric):
            low,high=[float(published[k][metric]) for k in refs]
            return (high-low)*1000
        hbf_delta=delta('hbf_span_ns')
        mq_delta=delta('mqsim_span_ns')
        for target in (expected,hbf_delta,mq_delta):
            assert abs((b-a)/target-1)<=.01
        service.append(dict(name=name,ours_us=x/1e6,hbf_sim_us=h/1e6,mqsim_us=m/1e6,
                            difference_HBFSim_pct=100*(x/h-1),difference_MQSim_pct=100*(x/m-1),
                            delta_us=(b-a)/1e6,expected_delta_us=expected/1e6,
                            hbf_delta_us=hbf_delta/1e6,mq_delta_us=mq_delta/1e6))
    write(directory/'service.csv',service)
    media=[]
    for r in public('media_saturation'):
        name=r['name']
        x=store['media',name]
        assert int(r['array_reads'])==x['senses'] and x['peak_sensing']==int(r['peak_active'])
        base=float(r['array_bandwidth_gbs'])
        media.append(dict(name=name,our_peak=x['peak_sensing'],published_peak=r['peak_active'],
                          ours_array_GBps=x['array_GBps'],hbf_sim_array_GBps=base,
                          delta_pct=100*(x['array_GBps']/base-1),
                          local_returned_GBps=x['wire_GBps'],published_returned_GBps=r['returned_bandwidth_gbs']))
    write(directory/'media.csv',media)
    by_name={x['name']:x['ours_array_GBps'] for x in media}
    assert all(by_name[f'grow_c{ch}_p1024_n1024']<by_name[f'grow_c{2*ch}_p1024_n1024'] for ch in [1,2,4,8])
    assert by_name['fixed_c16_p1024_n1024']<by_name['supply_c16_p1024_n256']<by_name['supply_c16_p1024_n512']


def pairs(store):
    def pair(a,b,ref=None):
        assert a['channels']==b['channels'] and a['rate']==b['rate']
        delta_bytes=b['useful_bytes']-a['useful_bytes']
        delta_ps=b['elapsed_ps']-a['elapsed_ps']
        assert delta_ps>0 and delta_bytes>0
        slope=delta_bytes/delta_ps
        factor=16/a['channels']
        return dict(small=a['suite']+'/'+a['name'],large=b['suite']+'/'+b['name'],channels=a['channels'],
                    B1_T1_TBps=a['wire_GBps']/1000,B2_T2_TBps=b['wire_GBps']/1000,delta_TBps=slope,
                    x16_if_symmetric_TBps=factor*slope if factor!=1 else '',
                    published_TBps=ref or '',relative_pct=100*(slope/ref-1) if ref else '')
    for rate in (188,192):
        for arm in ('cold','warm'):
            for k,n in [('cube',1),('module',1),('module',16),('long',128)]:
                yield pair(store[k,f'{arm}-{rate}-{n}'],store[k,f'{arm}-{rate}-{2*n}'])
            tag='cold' if arm=='cold' else 'hot'
            yield pair(store[tag+'16',f'{arm}-{rate}-16'],store[tag+'32',f'{arm}-{rate}-32'])
        yield pair(store['split',f'split-{rate}-1'],store['split',f'split-{rate}-2'])
    for k,arm,ref in [('sk','cold',3.0719),('sk','port16',.478),('sk','tsv32',1.006),
                      ('contrast','aligned',.524),('sk','strict',None),('sk','one',None)]:
        yield pair(store[k,f'{arm}-192-1'],store[k,f'{arm}-192-2'],ref)


def windows(store):
    for rate in (188,192):
        for arm in ('cold','warm'):
            for n in (1,2,16,32,128,256):
                key=f'{arm}-{rate}-{n}'
                single=store['module' if n<=32 else 'long',key]
                assert single['channels']==1 and single['useful_bytes']==n*2**20
                if n<=32:
                    group='cube' if n<=2 else ('hot' if arm=='warm' else 'cold')+str(n)
                    r=store[group,key]
                    assert r['channels']==16 and r['elapsed_ps']==single['elapsed_ps']
                    for field in ('useful_bytes','link_busy_ps','core_busy_ps','senses','beats'):
                        assert r[field]==16*single[field]
                else:
                    r=single
                gap=r['fill_plus_idle_ps']-r['first_response_issue_ps']-3000
                assert gap==0 and r['first_response_issue_ps']==(123163 if arm=='warm' else 2157063)
                throughput=16*n*2**20/r['elapsed_ps']
                yield dict(case=key,suite=r['suite'],channels=r['channels'],
                           module_MiB=n,single_module_GBps=single['wire_GBps'],
                           actual_window_TBps=r['wire_GBps']/1000,
                           x16_if_symmetric_TBps=throughput if n>32 else '',
                           fill_ps=r['fill_plus_idle_ps'],gap_ps=gap,
                           signed_vs_3000_GBps=1000*throughput-3000,
                           signed_vs_3008_GBps=1000*throughput-3008,
                           signed_vs_3072_GBps=1000*throughput-3072)


def main(directory,groups,suffix='001'):
    assert suffix.isalnum()
    directory.mkdir(parents=True,exist_ok=False)
    rows=[r for g in groups for r in checks(HERE/'results'/(g+'-'+suffix)/'raw',g)]
    write(directory/'cases.csv',rows)
    index={(x['suite'],x['name']):x for x in rows}
    if {'service','media'}<=set(groups):
        compare(index,directory)
    if set(groups)==set(GROUPS):
        write(directory/'pairs.csv',list(pairs(index)))
        write(directory/'windows.csv',list(windows(index)))
        for rate,n in [(192,4225),(188,37676)]:
            for p in [n-1,n]:
                x=index['threshold',f'critical-{rate}-{p}']
                assert x['fill_plus_idle_ps']==2160063
                assert (Fraction(16*p*4096,x['elapsed_ps'])>=3)==(p==n)
        a,b=[index['contrast',f'bank8-{i}'] for i in (0,1)]
        assert a['cache_B']==b['cache_B'] and (a['peak_sensing'],b['peak_sensing'])==(8,1)
        for n,v in [(1,19),(3,56),(64,1195)]:
            for mode in ('split','burst'):
                assert index['small',f'{mode}-{n}-64']['minimum_response_flits']==v
                for beats in (1,16,32,64):
                    name=f'{mode}-{n}-{beats}'
                    warm,cold=index['small',name],index['coldpack',name]
                    assert warm['minimum_response_flits']==cold['minimum_response_flits']
                    assert warm['useful_bytes']==cold['useful_bytes']
                    assert cold['senses']==n and warm['senses']==0
                    assert cold['elapsed_ps']>warm['elapsed_ps']
    print('Verified',len(rows),'deterministic cases across',len(groups),'suites')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('groups',nargs='*')
    parser.add_argument('--suffix',default='001')
    args=parser.parse_args()
    assert set(args.groups)<=set(GROUPS)
    main(args.directory,args.groups or GROUPS,args.suffix)
