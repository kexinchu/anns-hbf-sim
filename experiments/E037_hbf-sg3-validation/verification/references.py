"""T133. Independent arithmetic on Li et al. CSVs, SK counterexamples, and AoU Appendix D.
No dependency on the run generator, production code, or A's analysis.
"""
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
PUB = BASE.parent/'coordinator/public'
HOST_PAGE = 4096

def table(name, count):
    manifest = (PUB/'manifest.json').read_bytes()
    assert sha256(manifest).hexdigest() == '0c9f7ba37e7c00161a320b29b360548cff31ede31865f9906e5405382575caf3'
    file = PUB/f'{name}.csv'
    assert sha256(file.read_bytes()).hexdigest() == json.loads(manifest)[file.name]['sha256']
    with file.open() as stream:
        t = {r['name']:r for r in csv.DictReader(stream)}
    assert len(t)==count
    return t

def li():
    windows, saturation = {}, {}
    fixed = table('external_summary', 8)
    for ch in (1,4):
        for kind, step in [('burst',10),('isolated',50_000)]:
            cases = [fixed[f'c{ch}_t{tr}_{kind}'] for tr in (1,15)]
            assert all((int(x['requests']), int(x['payload_bytes']))==(64,64*4096) for x in cases)
            for clock in ('hbf','mqsim'):
                t0,t1 = (float(row[clock+'_span_ns']) for row in cases)
                k = f'{clock}/{kind}/{ch}ch'
                active = 64//ch if step*ch<1000 else 1
                assert abs(t1-t0-14_000*active) < 0.001
                windows[k] = round(t1-t0, 3)
    for name,r in table('media_saturation',9).items():
        n, slots, offers, b, returned = (int(r[k]) for k in ('pages','active','producers','array_bytes','requested_bytes'))
        assert b==n*HOST_PAGE and returned==32*n
        assert int(r['array_reads'])==n and int(r['peak_active'])==min(slots,offers)
        # Each occupied array slot completes a 4 KiB page per 15 us.
        theoretical = slots*HOST_PAGE/15000
        assert math.isclose(theoretical,float(r['array_ceiling_gbs']))
        ratio = float(r['array_bandwidth_gbs'])/theoretical
        assert ratio<=min(1,offers/slots)+1e-7
        assert abs(ratio-float(r['service_efficiency']))<1e-7
        saturation[name] = dict(peak=min(slots,offers), efficiency=round(ratio,7))
    return dict(delta_ns=windows,array=saturation)

def pack(message_granules,count):
    """No control, idle gaps, closure, or inter-module sharing. Span into G0."""
    n,left=0,0
    for _ in range(count):
        todo=message_granules
        while todo:
            if not left:
                n+=1
                left=48
            transfer=min(left,todo)
            left-=transfer
            todo-=transfer
    return n

def wire():
    # HBF 512-bit ReadData and ReadReq from AoU Tables 41 and 33.
    resp = sum((4,2,2,9,3,14,3,1,2,512,8))
    req = sum((4,2,2,9,3,14,3,3,8,8,8,56))
    assert (resp,req)==(560,120)
    n_r,n_q=resp//40,req//40
    out = []
    for pages in (1,3,64):
        for width in (64,1024,2048,4096):
            replies = pages*width//64
            for mode in ('split','burst'):
                cmds = replies if mode=='split' else pages
                out.append(dict(mode=mode,pages=pages,width=width,commands=cmds,
                                ar_flits_min=pack(n_q,cmds),r_flits_min=pack(n_r,replies)))
    assert [rec['r_flits_min'] for rec in out if rec['width']==4096 and rec['mode']=='burst']==[19,56,1195]
    return out

def sk():
    def formula(size):
        return math.ceil((size+5)/16)*16*256/240
    # These are necessary rate limits, not fitted latency predictions.
    return dict(eq1_page_B=formula(4096),eq1_64_beats_B=64*formula(64),
                strict_16_bank_sense_only_GBps=16*16*4096/2000,
                one_port_16_ids_GBps_at_L0=16*16*4096/2181.4,
                core_only_GBps_at_2x32=16*2*32,
                held_16_bank_GBps_at_32ns=16*16*4096/2032,
                held_128_plane_GBps_at_32ns=16*128*4096/2032)

def permutation():
    mapped = {}
    logical = defaultdict(set)
    for dlu in range(128):
        group=dlu%16
        plane=dlu//16
        bank,die=divmod(group,4)
        physical=die*32+plane*4+bank
        assert physical not in mapped
        mapped[physical] = dlu
        logical[group].add(plane)
    assert set(mapped)==set(range(128)) and all(x==set(range(8)) for x in logical.values())
    assert all(p//32==dl%4 and 4*(p%4)+p//32==dl%16 for p,dl in mapped.items())
    return dict(groups=len(logical), uniquely_addressed_slots=len(mapped),pages_per_module=128*256*256,
                cold_GiB_per_16ch=16*128*256*256*4096//(1<<30),two_entry_MiB=16*128*2*4096//(1<<20))

if __name__=='__main__':
    print(json.dumps(dict(li=li(),aou=wire(),sk=sk(),mapping=permutation()),indent=2))
