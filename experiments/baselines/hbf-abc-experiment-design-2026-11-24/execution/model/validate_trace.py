"""Independent accounting/timeline checker for a complete noncancelled trace window."""
from collections import defaultdict

def validate(rows,cfg):
    requests={};sense={};core={};link={};visible={};released=set();last_resource_end={};rx=0;peak=0
    def service(r,key,rate):
        assert r['t_ps']>=last_resource_end.get(key,0),'resource overlap'
        minimum=(r['bytes']*10**12+rate-1)//rate
        assert r['end_ps']-r['t_ps']>=minimum,'undercharged service'
        last_resource_end[key]=r['end_ps']
    for r in rows:
        e=r['event'];t=r['t_ps']
        if e=='request':
            requests[r['id']]=r;assert r['known_ps']<=r['submit_ps']==t
            for p in r.get('parent_barrier_completion_ps',[]):assert p<=r['known_ps']
            for p in r['parent_ids']:assert visible[p]<=r['known_ps']
        elif e=='sense_start':sense[(r['flat_bank'],r['page'])]=t
        elif e=='sense_done':assert t-sense[(r['flat_bank'],r['page'])]>=cfg.sense_ps
        elif e=='core_start':
            # Integer product avoids fractional per-channel bandwidth.
            x=dict(r,bytes=r['bytes']*cfg.channels);service(x,('core',r['channel']),cfg.core_bytes_s)
            core[(r['channel'],r['page'])]=r['end_ps']
        elif e=='core_done':assert t==core[(r['channel'],r['page'])]
        elif e=='link_start':
            i=r['id'];assert i in requests;assert r['bytes']==requests[i]['wire_bytes']
            service(r,'link',cfg.link_bytes_s);link[i]=r['end_ps'];rx+=r['bytes'];peak=max(peak,rx)
            assert rx==r['rx_used'] and rx<=cfg.receiver_bytes
        elif e=='link_done':assert t==link[r['id']]
        elif e=='local_write_start':
            assert t>=link[r['id']];service(r,'local',cfg.local_write_bytes_s)
        elif e=='visible':
            i=r['id'];assert t>=link[i];visible[i]=t
        elif e=='release':
            i=r['id'];assert i not in released and visible[i]<=t;released.add(i)
            rx-=requests[i]['wire_bytes'];assert rx==r['rx_used'] and rx>=0
    assert len(released)==len(requests),'missing release';assert rx==0
    return dict(requests=len(requests),receiver_peak_bytes=peak,all_released=True)
