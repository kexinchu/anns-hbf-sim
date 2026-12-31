"""Static paired-service chart from the portable ledgers. Standard library only."""
from html import escape
import json,sys
from pathlib import Path

data=json.loads(Path(sys.argv[1]).read_text())['cases']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="808" viewBox="0 0 1060 808" role="img"><title>SG3 throughput and maintenance sensitivity</title><rect width="1060" height="808" fill="#ffffff"/>']
def text(x,y,s,size=15,color='#1b303f',weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" font-family="DejaVu Sans, sans-serif">{escape(s)}</text>')
def box(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{c}"/>')
text(32,43,'Which assumptions sustain 38,000 queries/s?',27,weight=700)
text(32,73,'LAION 30M    /    2 × 1,024 fixed requests    /    2 µs read sensing    /    EventLab + projected GPU costs',15,'#536674')
left=286
step=0.0138
blue='#194e78'
aqua='#17847b'
tan='#efb358'
text(940,115,'Front',14,weight=700,anchor='end')
text(1028,115,'Drained',14,weight=700,anchor='end')
for x in (0,10000,20000,30000,40000):
    text(left+x*step,115,str(x//1000)+'k',13,'#647783',anchor='middle')
    box(left+x*step,127,1,577,'#d4e1e6')
def row(key,title,y):
    d=data[key]
    x=d['qps']
    z=d['drained_qps']
    text(32,y+5,title)
    color=aqua if d['meets_both_front_timings'] else blue
    box(left,y-8,x*step,16,tan if z<x else color)
    box(left,y-8,z*step,16,color)
    text(940,y+5,f'{x:,.0f}',15,color,700,'end')
    text(1028,y+5,f'{z:,.0f}',15,'#19364a',400,'end')
text(32,149,'01   SENSING LANES PER BANK',13,weight=700)
for i,(k,s) in enumerate([('base','8 lanes  ·  baseline'),('half','4 lanes'),('pair','2 lanes'),('bank','1 lane  ·  strict bank')]):row(k,s,179+i*35)
text(32,325,'02   INTERFACE  ·  8 LANES',13,weight=700)
for i,(k,s) in enumerate([('port15','1.5 ns per command'),('port20','2.0 ns per command'),('sink25','2.5 TB/s receiver'),('loss110','Scoring loss × 1.10')]):row(k,s,355+i*35)
text(32,502,'03   MAINTENANCE  ·  8 LANES',13,weight=700)
for i,(k,s) in enumerate([('meta','GPU metadata only'),('batch8','Whole group'),('slice8','8-page turns'),('auto8','8-page + target erase'),('slice1','1-page turns')]):row(k,s,531+i*39)
x=left+38000*step
svg.append(f'<path d="M{x} 125 V705" stroke="#af3b39" stroke-width="2" stroke-dasharray="5 4"/>')
for x,c,s in [(33,aqua,'Both passes meet timing'),(291,blue,'Below target'),(458,tan,'Throughput difference when work remains'),(873,'#af3b39','38k target')]:
    box(x,731,13,13,c);text(x+20,743,s,13)
text(32,782,'Pooled queries/s. Drained includes unfinished maintenance. These are finite-window simulations, not device measurements.',14,'#536674')
svg.append('</svg>')
with Path(sys.argv[2]).open('x') as f:f.write('\n'.join(svg)+'\n')
