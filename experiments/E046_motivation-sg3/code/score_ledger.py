"""Replace the preliminary aggregate reconstructions with actual per-batch GPU times."""
from record import *
import numpy as np
def load(root,sp,ru):
    ret={}
    gt=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    if sp:
        raw=root(sp);src=json.loads((raw/'info.json').read_text())
        assert src['vram']<7*(1<<30)
        times={stem:[] for stem in src['source']}
        truth={}
        for stem,h in src['source'].items():
            with np.load(root('spann-supp-001')/'traces'/(stem+'.npz')) as z:
                truth[stem]=z['gt_hits'];rt=z['fresh_route_us']
                ret[stem]=(h,rt,times[stem],None)
        for i in range(256):
            sl=slice(4*i,4*i+4)
            with np.load(raw/f'b{i:03d}.npz') as z:
                for stem in times:
                    ans=z[stem+'_answer']
                    assert np.array_equal((ans[:,:,None]==gt[sl,None,:]).any(1),truth[stem][sl])
                    times[stem].append(float(z[stem+'_score_us']))
        for stem in times:
            h,rt,t,_=ret[stem];ret[stem]=(h,rt,np.array(t),None)
    if ru:
        raw=root(ru);src=json.loads((raw/'info.json').read_text())
        assert src['peak']<7*(1<<30) and src['groups']==45865
        for p in (200,260,300,320,365):
            with np.load(raw/f'p{p}.npz') as z:
                stem=f'rummy_p{p}_r{int(p==320)}'
                assert (z['answers'][:,:,None]==gt[:,None,:]).any(1).mean()==z['recall']
                ret[stem]=(str(z['trace_sha']),z['pre_us'],z['post_us'],z['compute_us'])
    return ret
