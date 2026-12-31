"""Check every B64 for duplicate reads and measure same-position reuse distances."""
import csv
import json

import numpy as np

from history import HERE, sha


def main():
    data=HERE.parent/'results/input-001/raw'
    baseline=json.loads((HERE/'historical.json').read_text())
    with open(data/'fees.csv') as f:
        rows=list(csv.DictReader(f))
    for rep in (0,1):
        file=data/f'pages{rep}.u32'
        assert sha(file)==baseline['passes'][rep]['page_sha']
        p=np.memmap(file,'<u4','r')
        at=0
        groups=[]
        for b in range(16):
            n=sum(int(x['pages']) for x in rows if int(x['rep'])==rep and int(x['batch'])==b)
            assert len(np.unique(p[at:at+n]))==n
            groups.append(n)
            at+=n
        assert at==len(p)
        # Modulo 2048 is a permutation of (channel,die,bank,plane). Within
        # each position the stable sort preserves command order.
        lane_order=p[np.argsort(p%2048,kind='stable')]
        o=np.argsort(lane_order,kind='stable')
        repeat=lane_order[o[1:]]==lane_order[o[:-1]]
        distance=np.diff(o)[repeat]
        min_distance=int(distance.min())
        assert min_distance>130
        yield dict(pass_id=rep,verified_distinct_pages_B64=groups,duplicate_pages_within_any_B64=0,
                   repeated_reads=len(distance),min_reuse_distance=min_distance,
                   intervening=min_distance-1,min_prior_deliveries=min_distance-128)


if __name__=='__main__':
    assert __debug__
    print(json.dumps(list(main()),indent=2))
