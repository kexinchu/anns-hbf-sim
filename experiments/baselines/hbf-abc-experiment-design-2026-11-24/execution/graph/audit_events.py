"""Stream complete first-window traces; independently check event lifecycles.

This audits the conditional model trace, not real HBF hardware correctness.
It does not load the simulator implementation.
"""
import argparse,collections,gzip,json
from pathlib import Path

class Audit:
    def __init__(self,cfg,code_base=20489175040,adj_base=23050321920):
        self.cfg=cfg;self.requests={};self.buffers={};self.busy={};self.core={}
        self.link=None;self.local=None;self.last=-1;self.last_request=0;self.rx=0
        self.counts=collections.Counter();self.max_pending=0;self.max_rx=0
        self.code_base=code_base;self.adj_base=adj_base;self.by_kind=collections.defaultdict(collections.Counter)
        self.sensed_pages=collections.defaultdict(set)
    def kind(self,address):
        return 'raw' if address<self.code_base else 'codes' if address<self.adj_base else 'adj'
    def bank(self,page):
        c=page%self.cfg['channels'];x=page//self.cfg['channels']
        b=x%self.cfg['banks_per_die'];d=(x//self.cfg['banks_per_die'])%self.cfg['dies_per_channel']
        return (c*self.cfg['dies_per_channel']+d)*self.cfg['banks_per_die']+b,c
    def feed(self,r):
        t=r['t_ps'];event=r['event'];assert t>=self.last;self.last=t;self.counts[event]+=1
        if event=='request':
            i=r['id'];assert i>self.last_request;self.last_request=i
            assert 0<=r['known_ps']<=r['submit_ps']==t
            assert r['address']//4096==r['page'] and 0<r['bytes']<=4096-r['address']%4096
            assert r['wire_bytes']==((r['address']+r['bytes']+63)//64-r['address']//64)*64
            self.requests[i]=dict(page=r['page'],stage='request',bytes=r['wire_bytes'])
            kind=self.kind(r['address']);self.by_kind[kind]['requests']+=1
            self.by_kind[kind]['logical_bytes']+=r['bytes'];self.by_kind[kind]['delivery_bytes']+=r['wire_bytes']
            self.max_pending=max(self.max_pending,len(self.requests));self.counts['logical_bytes']+=r['bytes'];self.counts['delivery_bytes']+=r['wire_bytes']
        elif event=='sense_start':
            b,c=self.bank(r['page']);assert b==r['flat_bank'] and b not in self.busy
            buf=self.buffers.setdefault(b,{})
            assert r['page'] not in buf and len(buf)<2
            buf[r['page']]=dict(refs=1,ready=False,sense_done=t+self.cfg['sense_ps'])
            self.busy[b]=r['page'];self.counts['sense_bytes']+=4096
            kind=self.kind(r['page']*4096);self.by_kind[kind]['sense_pages']+=1
            self.by_kind[kind]['repeat_sense_pages']+=r['page'] in self.sensed_pages[kind]
            self.sensed_pages[kind].add(r['page'])
        elif event in ('buffer_hit','inflight_merge'):
            b,c=self.bank(r['page']);slot=self.buffers[b][r['page']]
            assert slot['ready']==(event=='buffer_hit');slot['refs']+=1
        elif event=='sense_done':
            b,c=self.bank(r['page']);assert self.busy[b]==r['page'];assert self.buffers[b][r['page']]['sense_done']==t
            if self.cfg['sense_core_overlap']:del self.busy[b]
        elif event=='core_start':
            b,c=self.bank(r['page']);assert c==r['channel'] and c not in self.core
            expected=(4096*self.cfg['channels']*10**12+self.cfg['core_bytes_s']-1)//self.cfg['core_bytes_s']
            assert r['end_ps']==t+expected;self.core[c]=(r['page'],r['end_ps'])
        elif event=='core_done':
            b,c=self.bank(r['page']);assert self.core.pop(c)==(r['page'],t)
            self.buffers[b][r['page']]['ready']=True
            if not self.cfg['sense_core_overlap']:assert self.busy.pop(b)==r['page']
        elif event=='evict':
            b,c=self.bank(r['page']);slot=self.buffers[b].pop(r['page']);assert slot['ready'] and slot['refs']==0
        elif event=='link_start':
            q=self.requests[r['id']];assert self.link is None and q['stage']=='request'
            if self.cfg['mode']=='P3':
                b,c=self.bank(q['page']);assert self.buffers[b][q['page']]['ready']
            duration=(q['bytes']*10**12+self.cfg['link_bytes_s']-1)//self.cfg['link_bytes_s']
            assert r['end_ps']==t+duration;self.link=(r['id'],r['end_ps']);q['stage']='link'
            self.rx+=q['bytes'];assert self.rx==r['rx_used']<=self.cfg['receiver_bytes'];self.max_rx=max(self.max_rx,self.rx)
        elif event=='link_done':
            q=self.requests[r['id']];assert self.link==(r['id'],t);self.link=None;q['stage']='link_done'
            if self.cfg['mode']=='P3':
                b,c=self.bank(q['page']);slot=self.buffers[b][q['page']];slot['refs']-=1;assert slot['refs']>=0
        elif event=='local_write_start':
            q=self.requests[r['id']];assert self.local is None and q['stage']=='link_done'
            duration=(q['bytes']*10**12+self.cfg['local_write_bytes_s']-1)//self.cfg['local_write_bytes_s']
            assert r['end_ps']==t+duration;self.local=(r['id'],r['end_ps']);q['stage']='local'
        elif event=='visible':
            q=self.requests[r['id']];assert self.local==(r['id'],t);self.local=None;q['stage']='visible'
        elif event=='release':
            q=self.requests.pop(r['id']);assert q['stage']=='visible';self.rx-=q['bytes'];assert self.rx==r['rx_used']>=0
        else:raise ValueError('unrecognized event '+event)
    def finish(self):
        assert not self.requests and not self.busy and not self.core and self.link is None and self.local is None and self.rx==0
        assert all(s['refs']==0 and s['ready'] for slots in self.buffers.values() for s in slots.values())
        return dict(passed=True,counters=dict(self.counts),peak_pending_requests=self.max_pending,peak_receiver_bytes=self.max_rx,
            per_kind={k:dict(v,unique_sensed_pages=len(self.sensed_pages[k])) for k,v in self.by_kind.items()})

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--input-manifest',type=Path);a=p.parse_args()
    manifest=a.input_manifest or a.run.parents[1]/'input-full-sha256.json'
    files=json.loads(manifest.read_text())['files']
    raw=next(r['bytes']-8 for r in files if r['path'].endswith('/base.10M.fbin'))
    codes=next(r['bytes']-8 for r in files if r['path'].endswith('/laion256_pq_compressed.bin'))
    code_base=(raw+4095)//4096*4096;adj_base=(code_base+codes+4095)//4096*4096
    summary=json.loads((a.run/'summary.json').read_text());audits={m:Audit(s['config'],code_base,adj_base) for m,s in summary['models'].items()}
    with gzip.open(a.run/'model-events-first-window.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line);audits[row['model']].feed(row)
    result={m:audit.finish() for m,audit in audits.items()}
    for r in result.values():assert r['counters']['delivery_bytes']==summary['windows'][0]['actual_union_delivery_bytes']
    out=dict(models=result,scope='independent conditional trace lifecycle/resource audit, not hardware calibration; per-kind physical bytes apply ONLY to this trace32',
        arenas=dict(code_base=code_base,adj_base=adj_base),query_scope=summary['full_event_scope'],
        repeat_sense_scope='Repeated activations are not evidence requiring a controller: whole-page GPU cache fill and fully resident metadata remain compatible alternatives.')
    (a.run/'event-lifecycle-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
