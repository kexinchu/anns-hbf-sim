"""A matched two-slot gate changes only admission and its fee. Other arms use the calibrated tariff."""
import sys
from common import *
import pricing
from replay import replay
original=pricing.setup
def setup(case,name):
    if name!='k2g1':return original(case,name)
    ref=pinned(P/'results/small-001','fit320/fees.csv')
    fees=rows(ref);deltas=[]
    for a in fees:
        if int(a['group'])==1:
            fee=2 if int(a['batch']) else 0
            a['pre_ticks']=int(a['pre_ticks'])+fee*TICKS
            deltas.append(dict(rep=a['rep'],batch=a['batch'],groups=2,gate_us=fee,control_us=0,score_extra_us=0))
    save(case/'deltas.csv',deltas);save(case/'fees.csv',fees)
    return dict(name=name,slots=2,lead=2,gate=1,calibrated=True,extra_us=2,inputs={str(ref):sha(ref)})
if __name__=='__main__':
    pricing.setup=setup
    for name in sys.argv[3:]:replay(Path(sys.argv[1]),sys.argv[2],name)
