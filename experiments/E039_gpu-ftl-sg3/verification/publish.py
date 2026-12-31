"""Exercise the measured-fee schema and test the first visible doorbell on a tail."""
from pathlib import Path
import json
import argparse
from ledger import H,ROOT,rows,digest
from micro import call


def main(out):
    out.mkdir()
    app=ROOT/'build-e039/anns_sg3_replay'
    bill=H.parent/'results/price-001/raw/resident/fees.csv'
    stream=H.parent/'gpu/device-001/commands0.bin'
    with stream.open('rb') as f:
        sample=f.read(257*16)
    assert len(sample)==257*16
    original=bill.read_text()
    head,one,rest=original.split('\n',2)
    zero=one.rsplit(',',1)[0]+',0'
    checks={}
    for label,title,first in [('good',head,one),('typo',head[:-1],one),('trailing',head+' ',one),
        ('missing',head,one.rsplit(',',1)[0]),('free',head,zero),
        ('extra',head,one+',1'),('negative',head,zero[:-1]+'-1'),('old_with_extra',head.rsplit(',',1)[0],one)]:
        d=out/label
        d.mkdir()
        (d/'fees.csv').write_text(title+'\n'+first+'\n'+rest)
        (d/'commands0.bin').write_bytes(sample)
        checks[label]=call([app,'--gpu-sq',d,'0','2','0',d/'run','257'],reject=label!='good')
        if label!='good':
            assert not (d/'run/stats.json').exists()
    g=rows(out/'good/run/groups.csv')[0]
    b=rows(out/'good/run/bells.csv')
    p=rows(bill)[0]
    assert g['first']==p['front_ticks']+p['publish_ticks']
    assert [x['count'] for x in b]==[256,1]
    assert [x['first_ordinal'] for x in b]==[0,256]
    assert all(x['visible_ticks']==g['first'] and x['consume_ticks']>=g['first'] for x in b)
    return dict(exe=digest(app),fees=digest(bill),timings=b,rejected={k:v for k,v in checks.items() if k!='good'})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_folder')
    arg=ap.parse_args().new_folder
    assert Path(arg).name==arg
    root=H/arg
    res=main(root)
    (root/'review.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2))
