"""Independently verify raw E037 run ledgers, references and finite-window arithmetic.
Invoke with the chosen run IDs. Only reads files under the experiment directory.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json
import sys
from events import inspect, ceildiv, require
from references import table,wire

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
def sha(b):return sha256(b).hexdigest()

def one(run):
    raw=EXP/'results'/run/'raw'
    meta=json.loads((raw.parent/'run.json').read_text())
    assert meta['run_id']==run and meta['status']=='completed' and meta['exit_code']==0
    source=meta['source_versions']
    assert sha((raw/'hbf_detailed_read').read_bytes())==source['binary']
    for name,fp in source['sha256'].items():
        archived=raw/'source'/name
        source_file=archived if archived.exists() else ROOT/name
        if name.endswith('configs/protocol.md') and sha(source_file.read_bytes())!=fp:
            source_file=EXP/'configs/protocol-before-review.md'
        assert sha(source_file.read_bytes())==fp,name
    receipts=[json.loads(s) for s in (raw/'cases.jsonl').read_text().splitlines()]
    assert len({r['name'] for r in receipts})==len(receipts)>0
    report={}
    for item in receipts:
        key=item['name']
        assert item['returncode']==0
        args=item['argv']
        opts={k[2:].replace('-','_'):v if k=='--mode' else int(v) for k,v in zip(args[::2],args[1::2],strict=True)}
        data=gzip.decompress((raw/(key+'.tsv.gz')).read_bytes())
        events=gzip.decompress((raw/(key+'.jsonl.gz')).read_bytes())
        assert sha(data)==item['input_sha256'] and sha(events)==item['output_sha256']
        trace=[tuple(map(int,l.split())) for l in data.splitlines()]
        logs=list(map(json.loads,events.splitlines()))
        cfg,t=logs[0],logs[-1]
        assert (cfg['kind'],t['kind'],t['drained'])==('config','summary',1)
        assert all(cfg[k]==v for k,v in opts.items())
        H,D,L,P=[cfg[k] for k in ('channels','dies','banks','planes')]
        slots=D*L
        assert cfg['capacity_bytes']==H*2**35==H*D*L*cfg['blocks_per_bank']*256*4096
        assert cfg['cache_bytes']==H*slots*8192 and cfg['physical_banks']==H*slots
        assert cfg['arbitration_banks']==H*slots//(P if cfg['serial_bank'] else 1)
        assert cfg['link_rate']==cfg['link_bytes_ns'] and cfg['link_rate'] in (188,192)
        assert (cfg['decode_ps'],cfg['request_ps'],cfg['response_fixed_ps'],cfg['core_propagation_ps'])==(
            (100000,23063,3000,2000) if cfg['sk_stages'] else (0,163,100,0))
        qd=cfg['qd']
        banks=Counter()
        buses=Counter()
        replies=Counter()
        pages=set()
        subset=item['path']
        for i,(a,first,n) in enumerate(trace):
            assert first==0 and n==item['beats']
            pages.add(a)
            page,ch=divmod(a,H)
            assert ch==i%H and page<2**23
            row,sel=divmod(page,slots)
            die,lane=divmod(sel,L)
            if P>1 or subset=='one-aligned':
                assert (P,D,L) in [(8,4,32),(1,4,4)]
                logical_bank=4*(lane%4)+die
                plane=lane//4
                logical=row*slots+16*plane+logical_bank
            else:logical=page
            wanted=i//H
            if subset=='warm':wanted%=slots
            if subset=='same-bank':wanted*=16
            assert logical==wanted,(run,key,i,logical,wanted)
            if not cfg['warm']:
                banks[ch,die,lane%(L//P) if cfg['serial_bank'] else lane]+=1
                buses[ch,die%cfg['cores']]+=1
            replies[ch]+= (n*ceildiv(64000,cfg['link_rate']) if cfg['mode']=='split'
                           else ceildiv(n*64000,cfg['link_rate']))
        N=len(trace)
        assert len(pages)==(min(H*slots,N) if cfg['warm'] else N)
        assert cfg['warmed_pages']==len(pages)*cfg['warm']
        assert N==item['n']==t['requests']
        assert t['useful_bytes']==N*item['beats']*64==t['beats']*64
        assert t['commands']==(N if cfg['mode']=='burst' else t['beats'])
        assert t['senses']==sum(banks.values()) and t['senses']+t['cache_hits']==t['commands']
        assert t['peak_port']<=min(cfg['mocs'],cfg['port_ids'])
        assert t['peak_accepted']<=t['peak_port']
        assert t['peak_qd']==min(qd,N)
        assert t['peak_sensing']<=min(cfg['arbitration_banks'],N,qd)
        assert t['link_busy_ps']==sum(replies.values()) and t['max_link_ps']==max(replies.values())
        assert t['decodes']==t['commands']*cfg['sk_stages']
        core=ceildiv(4096000,cfg['core_bytes_ns'])
        hold=core+cfg['core_propagation_ps']+cfg['tr_ps']
        assert t['core_busy_ps']==core*t['senses']
        elapsed=t['last_response_ps']
        assert elapsed==t['elapsed_ps'] and elapsed>=t['max_link_ps']
        assert elapsed>=max(banks.values(),default=0)*hold
        assert elapsed>=max(buses.values(),default=0)*core
        if H==1 or len(set(replies.values()))==1:
            idle=elapsed-t['first_response_issue_ps']-t['max_link_ps']-cfg['response_fixed_ps']
            assert idle>=0
        else:idle=None
        detailed=not cfg['summary_only']
        if detailed:
            inspect(logs,trace,opts)
        else:assert len(logs)==2
        report[key]=dict(full=detailed,time_ps=elapsed,bytes=t['useful_bytes'],GBps=t['useful_bytes']*1000/elapsed,
                       rate=cfg['link_rate'],channels=H,peak=t['peak_sensing'],port=t['peak_port'],
                       window_idle_ps=idle,first_wire_ps=t['first_response_issue_ps'],max_link_ps=t['max_link_ps'],
                       core_wait_ps=t['core_wait_ps'],core_util=t['core_busy_ps']/(elapsed*H*cfg['cores']),
                       n=N,cache_bytes=cfg['cache_bytes'],file_sha256=item['input_sha256'])
    return dict(suite=meta['dataset']['suite'],binary=source['binary'],cases=report)

def compare(result):
    derived={}
    assert len({r['binary'] for r in result.values()})==1
    assert next(iter(result.values()))['binary']==json.loads(
        (EXP/'verification/round-1/run.jsonl').read_text().splitlines()[0])['exe_sha256']
    by={r['suite']:r['cases'] for r in result.values()}
    if 'service' in by:
        ref=table('external_summary',8)
        assert set(ref)==set(by['service'])
        arr={}
        for channel in (1,4):
            for mode in ('burst','isolated'):
                names=[f'c{channel}_t{tr}_{mode}' for tr in (1,15)]
                a,b=[by['service'][k] for k in names]
                assert a['bytes']==b['bytes']==262144 and a['channels']==b['channels']==channel
                d=(b['time_ps']-a['time_ps'])/1000
                comparison=[float(ref[names[1]][k])-float(ref[names[0]][k]) for k in ('hbf_span_ns','mqsim_span_ns')]
                assert all(abs(d-x)<=max(1,abs(x)*0.01) for x in comparison)
                arr[f'{channel}ch-{mode}']=d
        derived['service_delta_ns']=arr
    if 'media' in by:
        ref=table('media_saturation',9)
        media=by['media']
        assert set(media)==set(ref)
        arr={}
        for k,v in media.items():
            r=ref[k]
            assert v['peak']==int(r['peak_active']) and v['n']==int(r['array_reads'])
            assert v['bytes']==2*int(r['requested_bytes'])
            gbs=v['n']*4096000/v['time_ps']
            arr[k]=[gbs,float(r['array_bandwidth_gbs']),100*(gbs/float(r['array_bandwidth_gbs'])-1)]
        derived['array_GBps_ours_paper_delta_pct']=arr
    if 'small' in by:
        small=by['small']
        with (EXP/'analysis/packing.csv').open() as stream:
            packed={(r['mode'],int(r['requests']),int(r['bytes_per_request'])):r for r in csv.DictReader(stream)}
        assert len(packed)==24
        for x in wire():
            key=f"{x['mode']}-{x['pages']}-{x['width']//64}"
            assert small[key]['bytes']==x['pages']*x['width']
            row=packed[x['mode'],x['pages'],x['width']]
            assert int(row['commands'])==x['commands']
            assert int(row['request_min_flits'])==x['ar_flits_min']
            assert int(row['response_min_flits'])==x['r_flits_min']
            assert int(row['observed_window_ps'])==small[key]['time_ps']
            if 'coldpack' in by:
                paired=by['coldpack'][key]
                assert paired['file_sha256']==small[key]['file_sha256']
                assert paired['peak']>0 and small[key]['peak']==0
                assert paired['max_link_ps']==small[key]['max_link_ps']
        assert small['plane']['file_sha256']==small['strict']['file_sha256']
        assert small['plane']['cache_bytes']==small['strict']['cache_bytes']==16777216
        assert small['one-cold']['time_ps']==2181397 and small['one-warm']['time_ps']==147497
    if 'contrast' in by:
        a,b=map(by['contrast'].get,['bank8-0','bank8-1'])
        assert a['peak']==8 and b['peak']==1 and a['time_ps']<b['time_ps']
        assert a['file_sha256']==b['file_sha256']
    pairs={}
    for name,run in result.items():
        for k,v in run['cases'].items():
            parts=k.rsplit('-',2)
            if len(parts)!=3 or parts[1] not in ('188','192'):continue
            arm,rate,n=parts
            n=int(n)
            label=f"{v['channels']}ch-{arm}-{rate}"
            host=pairs.setdefault(label,{})
            if n in host: assert host[n]==v
            host[n]=v
    slopes={}
    for label,measurements in pairs.items():
        for m in [1,16,128]:
            if m not in measurements or 2*m not in measurements: continue
            a,b=measurements[m],measurements[2*m]
            assert b['bytes']==2*a['bytes']==2*m*2**20*a['channels']
            rate=(b['bytes']-a['bytes'])*1000/(b['time_ps']-a['time_ps'])
            slopes[label+f'-{m}to{m*2}']=[b['GBps'],rate]
    derived['full_then_incremental_GBps']=slopes
    if 'threshold' in by:
        crossed={}
        for rate,ch in [(188,1),(192,16)]:
            n=ceildiv(3*2160063,16*4096-3*ceildiv(4096000,rate))
            for pages in [n-1,n]:
                k=f'critical-{rate}-{pages}'
                v=by['threshold'][k]
                assert v['window_idle_ps']==0 and v['channels']==ch and v['n']==pages*ch
                assert v['time_ps']==2160063+pages*ceildiv(4096000,rate)
                assert (16*4096*pages>=3*v['time_ps'])==(pages==n)
                crossed[k]=dict(actual_channels=ch,aggregate_if_symmetric_TBps=v['GBps']*16/ch/1000)
        derived['crossings']=crossed
    if 'sk' in by and 'contrast' in by:
        refs={}
        for arm,ref in [('cold',3.0719),('port16',.478),('aligned',.524),('tsv32',1.006)]:
            full,slope=slopes[f'16ch-{arm}-192-1to2']
            refs[arm]=dict(reference_TBps=ref,full_2MiB_error_pct=(full/(1000*ref)-1)*100,
                           delta_error_pct=(slope/(1000*ref)-1)*100)
        derived['sk_development_comparisons']=refs
        for length in (1,2):
            data={k:by['sk'][f'{k}-192-{length}'] for k in ('cold','port16','strict','tsv32')}
            aligned=by['contrast'][f'aligned-192-{length}']
            assert len({v['file_sha256'] for v in data.values()})==1
            assert data['cold']['peak']==2048 and data['strict']['peak']==aligned['peak']==256
            assert data['port16']['port']==16 and data['cold']['port']==128
            assert data['tsv32']['core_wait_ps']>data['cold']['core_wait_ps']
            assert data['cold']['time_ps']<min(data[k]['time_ps'] for k in ('port16','tsv32','strict'))
    return derived

if __name__=='__main__':
    runs={f:one(f) for f in sys.argv[1:]}
    print(json.dumps(dict(checks=compare(runs),runs=runs),indent=2))
