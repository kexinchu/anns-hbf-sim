"""Render paired service results using the registered and historical ledgers."""
import csv
from pathlib import Path
import sys
from record import E,ROOT

def render(summary,out):
    def rows(p):
        with p.open() as f:return list(csv.DictReader(f))
    old=rows(ROOT/'experiments/E038_anns-sg3-replay/analysis/matrix-001/summary.csv')
    data=rows(summary)
    def pair(source,mode,arb='plane',tr=2):
        vals=sorted((int(r['rep']),float(r['qps'])) for r in source
                    if r.get('policy','old')==mode and r.get('arbitration',r.get('mode'))==arb and int(r['tr_us'])==tr)
        assert [a for a,b in vals]==[0,1]
        return [v for _,v in vals]
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 560" width="1060" height="560">',
       '<title>LAION 30M ANNS, two-pass modeled QPS under GPU-managed page reads</title>',
       '<rect width="1060" height="560" fill="#fff"/>',
       '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#14283c">']
    def text(x,y,body,size=14,weight=400,align='start',color='#14283c'):
        a.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{body}</text>')
    def line(x1,y1,x2,y2,color='#dbe2e8',width=1,dash='none'):
        a.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def circle(x,y,c):a.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="#fff" stroke-width="1"/>')
    green,blue='#087869','#3554a2'
    text(34,38,'GPU-managed ANNS on one SG3 stack',25,700)
    text(34,63,'LAION 30M   /   B64, W2   /   1,024 repeated queries per pass   /   Target GPU timing model',15,400,color='#516476')
    line(34,82,1026,82)
    text(34,112,'A    Independent planes, 2 µs',17,700)
    for i,(label,c) in enumerate([('Pass 1',green),('Pass 2',blue)]):
        circle(795+i*114,106,c);text(810+i*114,111,label,14)
    x=lambda q:255+(q-37800)*.72
    for q in range(37800,38601,200):
        line(x(q),128,x(q),301,'#a93f25' if q==38000 else '#e4eaef',1.6 if q==38000 else 1,'5 3' if q==38000 else 'none')
        text(x(q),322,f'{q:,}',13,600 if q==38000 else 400,'middle','#a93f25' if q==38000 else '#516476')
    for i,(name,v) in enumerate([('Original E038 fees',pair(old,'old')),('GPU, original order',pair(data,'resident')),
                                ('GPU, no tie table',pair(data,'stable')),('GPU, old overheads',pair(data,'residual'))]):
        y=151+43*i;text(34,y+4,name,14,550)
        line(x(v[0]),y-6,x(v[1]),y+6,'#aab9c7',2)
        for j,(q,c) in enumerate(zip(v,[green,blue])):
            circle(x(q),y-6+12*j,c);text(930+94*j,y+4,f'{q:,.1f}',14,600,'end',c)
    text(1025,322,'QPS per pass',13,400,'end','#516476')
    line(34,344,1026,344)
    text(34,375,'B    Pooled QPS by arbitration and sensing time',17,700)
    for i,arb in enumerate(['plane','bank']):
        y=409+52*i
        text(34,y+15,['Independent planes','Strict same bank'][i],14,550)
        for j,t in enumerate([2,3,4]):
            p=pair(data,'resident',arb,t)
            v=2/(1/p[0]+1/p[1])
            left=252+265*j
            if i==0:text(left,398,f'{t} µs',13,500,color='#516476')
            a.append(f'<rect x="{left}" y="{y}" width="162" height="18" fill="#f0f3f6"/><rect x="{left}" y="{y}" width="{162*v/40000}" height="18" fill="{green if not i else "#a75533"}"/>')
            text(left+232,y+14,f'{v:,.0f}',14,600,'end')
    text(34,530,'The dashed line marks 38,000 QPS. The two passes share queries. No physical HBF throughput was measured.',14,400,color='#516476')
    a+=['</g>','</svg>']
    with out.open('x') as f:f.write('\n'.join(a)+'\n')
if __name__=='__main__':render(*map(Path,sys.argv[1:]))
