"""Exact finite egress and serialization accounting for normal read-only traces."""
import collections


def account(rows, serial, capacity=8):
    assert type(serial) is int and serial>0
    assert type(capacity) is int and capacity>0
    state=collections.defaultdict(lambda:{'last':0,'ready':{},'issued':{},'leases':{},'area':0,'queue_area':0,'full_ps':0,'peak':0,'wait_sum':0,'lease_sum':0,'commands':0,'free':0})
    last=-1
    for row in rows:
        t=row['ps'];assert type(t) is int and t>=last;last=t
        action=row['action']
        if action not in ('egress-ready','response-issue','delivered'):continue
        s=state[row['channel']];identity=row['id'];dt=t-s['last'];s['last']=t
        s['area']+=len(s['leases'])*dt;s['queue_area']+=len(s['ready'])*dt
        if len(s['leases'])==capacity:s['full_ps']+=dt
        if action=='egress-ready':
            assert identity not in s['leases'] and identity not in s['issued']
            s['leases'][identity]=t;s['ready'][identity]=t
            assert len(s['leases'])<=capacity,'egress capacity exceeded'
            s['peak']=max(s['peak'],len(s['leases']))
        elif action=='response-issue':
            assert identity in s['ready'] and t>=s['free'],'response overlap'
            s['wait_sum']+=t-s['ready'].pop(identity);s['issued'][identity]=t;s['free']=t+serial
        else:
            assert identity in s['issued'] and identity in s['leases']
            assert t-s['issued'].pop(identity)==serial+100
            s['lease_sum']+=t-s['leases'].pop(identity);s['commands']+=1
    result=[]
    for ch,s in sorted(state.items()):
        assert not s['leases'] and not s['ready'] and not s['issued'],'resource leak'
        assert s['area']==s['lease_sum'],'lease integral mismatch'
        assert s['queue_area']==s['wait_sum'],'queue integral mismatch'
        assert s['lease_sum']==s['wait_sum']+s['commands']*(serial+100)
        result.append({'channel':ch,'commands':s['commands'],'egress_peak':s['peak'],
          'egress_residence_ps':s['area'],'queue_wait_ps':s['queue_area'],
          'egress_full_ps':s['full_ps'],'serialization_busy_ps':s['commands']*serial})
    return result
