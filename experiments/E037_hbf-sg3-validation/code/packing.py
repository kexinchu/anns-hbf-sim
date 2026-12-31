"""Compute independent AoU granule counts from each observed response beat."""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
import sys
from pathlib import Path
from run import HERE
from analyze import write

# AoU 0.8 HBF Profile Tables 33 and 41. All sizes measured in bits.
REQUEST=(4,2,2,9,3,14,3,3,8,8,8,56)
RESPONSE=(4,2,2,9,3,14,3,1,2,512,8)
GRANULE=40
UNITS_PER_FLIT=48


def put(stream,ch,field_widths):
    """Pack a continuous stream on this module, allowing messages to straddle flits."""
    assert sum(field_widths)%GRANULE==0
    for _ in range(sum(field_widths)//GRANULE):
        if not stream[ch] or stream[ch][-1]==UNITS_PER_FLIT:
            stream[ch].append(0)
        stream[ch][-1]+=1


def inspect(path):
    records=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
    cfg,last=records[0],records[-1]
    assert not cfg['summary_only']
    assert last['senses']==(0 if cfg['warm'] else last['requests'])
    assert last['core_busy_ps']==last['senses']*((4096000+cfg['core_bytes_ns']-1)//cfg['core_bytes_ns'])
    requests=defaultdict(list)
    responses=defaultdict(list)
    commands={}
    live=set()
    done=Counter()
    turns=Counter()
    earliest={}
    busy=Counter()
    for r in records[1:-1]:
        k,ch,i,t=r['kind'],r.get('ch'),r.get('attempt'),r['at_ps']
        if k=='handoff':
            assert i not in commands and (ch,r['axi']) not in live
            commands[i]=r
            live.add((ch,r['axi']))
            put(requests,ch,REQUEST)
        elif k=='response-issue':
            assert i in commands and i not in earliest
            earliest[i]=t
            size=commands[i]['bytes']
            busy[ch]+=(size*1000+cfg['link_rate']-1)//cfg['link_rate']
        elif k=='beat':
            assert r['index']==turns[i]
            assert r['token']==commands[i]['addr']//64+turns[i]+1
            turns[i]+=1
            assert t==earliest[i]+cfg['response_fixed_ps']+(turns[i]*64000+cfg['link_rate']-1)//cfg['link_rate']
            put(responses,ch,RESPONSE)
        elif k=='response':
            assert r['axi']==commands[i]['axi'] and turns[i]*64==r['bytes']
            live.remove((ch,r['axi']))
            done[commands[i]['id']]+=r['bytes']
    assert not live and len(commands)==last['commands'] and len(done)==last['requests']
    assert sum(done.values())==last['useful_bytes'] and sum(turns.values())==last['beats']
    assert sum(busy.values())==last['link_busy_ps'] and last['elapsed_ps']>=max(busy.values())
    actual=sum(map(len,responses.values()))
    assert actual==(14*last['beats']+47)//48  # all test inputs live on one module
    return dict(mode=cfg['mode'],requests=last['requests'],bytes_per_request=last['useful_bytes']//last['requests'],
                commands=last['commands'],beats=last['beats'],request_min_flits=sum(map(len,requests.values())),
                response_min_flits=actual,payload_B=last['useful_bytes'],link_busy_ps=last['link_busy_ps'],
                observed_window_ps=last['elapsed_ps'],ideal_response_packing_fraction=last['useful_bytes']/(256*actual))


def main(out,temperature='warm'):
    raw=HERE/'results'/dict(warm='small-001',cold='coldpack-001')[temperature]/'raw'
    rows=[inspect(raw/f'{m}-{n}-{beats}.jsonl.gz') for n in (1,3,64) for beats in (1,16,32,64)
          for m in ('split','burst')]
    for left,right in zip(rows[0::2],rows[1::2],strict=True):
        assert left['response_min_flits']==right['response_min_flits']
        assert left['request_min_flits']>=right['request_min_flits']
    assert sum(REQUEST)==120 and sum(RESPONSE)==560
    assert [r['response_min_flits'] for r in rows if r['bytes_per_request']==4096 and r['mode']=='split']==[19,56,1195]
    write(out,rows)
    # Zhang et al. Equation (1), no replay. The two accounting interpretations
    # yield different numbers. Neither controls the event simulator.
    def w(payload):
        return ((payload+5+15)//16)*16*Fraction(256,240)
    print('Observed 24 traces. Whole-page w:',float(w(4096)),'64 messages:',float(64*w(64)))


if __name__=='__main__':
    main(Path(sys.argv[1]),*sys.argv[2:])
