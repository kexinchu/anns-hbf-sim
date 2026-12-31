"""Render the precomputed workload bounds. No timing simulation or curve fitting."""
import csv
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from html import escape
from pathlib import Path

here = Path(__file__).resolve().parent
with (here.parent / 'analysis/bounds.csv').open() as f:
    rows = list(csv.DictReader(f))
for r in rows:
    assert int(r['excludes_34k']) == (float(r['qps_upper']) < 34000)
    assert int(r['excludes_10ms']) == (float(r['mean_ms_lower']) > 10)
    assert r['qd'] == '20000'

def outcome(r):
    return int(r['excludes_34k']), int(r['excludes_10ms'])

counts = Counter(map(outcome, rows))
groups = [(1,1), (1,0), (0,0)]
assert len(rows)==324 and set(counts)==set(groups)
view = {(int(r['physical_banks']),int(r['tr_ps']),int(r['cores']),int(r['core_bytes_ns'])): r
        for r in rows if r['mode']=='split' and r['mocs']=='256'}
assert len(view)==54
ink, muted = '#12263a', '#40556a'
palette = {(1,1):('#f7dedb','#832d27','×'),(1,0):('#faedcf','#774705','Q'),(0,0):('#d5eee9','#095d55','?')}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1130" height="902" viewBox="0 0 1130 902" role="img" aria-labelledby="title desc">',
       '<title id="title">Cold-read resource bounds for the LAION 30M trace</title>',
       '<desc id="desc">Each cell gives an upper bound in thousands of queries per second and a lower bound in milliseconds for mean batch latency. Open cells do not establish feasibility.</desc>',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="DejaVu Sans, sans-serif" font-variant-numeric="tabular-nums">']

def text(x,y,s,size=15,fill=ink,weight=400,anchor='middle'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>')

text(38,44,'Which configurations can we rule out?',31,weight=700,anchor='start')
text(39,75,'LAION 30M  /  31,143,678 cold page ranges  /  16 channels  /  20,000 page slots',17,muted,anchor='start')
text(39,109,'Each cell shows the throughput ceiling (kQPS) above the mean latency floor (ms).',17,weight=700,anchor='start')
text(39,134,'64 B commands with up to 256 outstanding per channel. Every miss fills 4 KiB over a shared Core link.',15,muted,anchor='start')
for j in range(2):
    x = 240+j*432
    rect(x,155,417,34,'#e6edf3')
    text(x+208,178,['1 Core link per channel','4 Core links per channel'][j],16,weight=700)
    for k,rate in enumerate((16,64,256)):
        text(x+k*140+68,211,f'{rate} GB/s',15,muted,600)
text(86,211,'Banks',15,muted,600)
text(183,211,'tR (µs)',15,muted,600)
for i,banks in enumerate((256,1024,4096)):
    y0 = 223+i*173
    rect(36,y0,98,161,'#f0f4f8')
    text(85,y0+87,f'{banks:,}',19,weight=700)
    for j,tr in enumerate((1500000,2720000,20000000)):
        y = y0 + j*55
        text(183,y+31,f'{tr/1e6:g}',17,weight=600)
        for k,cores in enumerate((1,4)):
            for col,rate in enumerate((16,64,256)):
                r = view[banks,tr,cores,rate]
                x = 240+k*432+col*140
                bg,fg,label = palette[outcome(r)]
                rect(x,y,137,51,bg)
                text(x+17,y+31,label,15,fg,700)
                text(x+76,y+21,f"≤ {(Decimal(r['qps_upper'])/1000).quantize(Decimal('0.01'), rounding=ROUND_CEILING)}",16,fg,700)
                text(x+76,y+41,f"≥ {Decimal(r['mean_ms_lower']).quantize(Decimal('0.01'), rounding=ROUND_FLOOR)}",14,fg)
for x,key,label in zip((38,374,757),groups,('Both targets excluded','34k QPS excluded only','Neither excluded')):
    bg,fg,mark = palette[key]
    rect(x,752,30,28,bg)
    text(x+15,772,mark,15,fg,700)
    text(x+40,772,label,16,fg,700,'start')
text(39,814,f"Across 324 scenarios with both modes and three credit limits, {counts[1,1]} exclude both, {counts[1,0]} exclude only 34k, {counts[0,0]} remain open.",15,ink,600,'start')
text(39,844,'The targets are ≥ 34,000 QPS and mean latency ≤ 10 ms. Core rates are per link. Bounds are rounded outwards.',15,muted,anchor='start')
text(39,869,'Open cases still require scheduling, power, GPU and device validation. These bounds assume one sense per range.',15,muted,anchor='start')
svg.append('</g></svg>')
print('\n'.join(svg))
