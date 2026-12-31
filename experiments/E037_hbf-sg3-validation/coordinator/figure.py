"""Render the numerical comparison using only a verified E037 report."""
from html import escape
from pathlib import Path
from check import audit

D = Path(__file__).resolve().parent
INK, TEXT, DIM, GRID, GREEN, BLUE = '#122a40','#30485d','#53697c','#dce4eb','#006d5f','#2455a6'


def render(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="760" viewBox="0 0 1500 760">',
           '<title>HBF SG3 详细协议模拟的整窗吞吐与资源降配</title>',
           '<rect width="1500" height="760" fill="#ffffff"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif">']
    def rect(x,y,w,h,c,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def label(x,y,txt,size=22,weight=400,color=TEXT,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(str(txt))}</text>')
    label(56,66,'3 TB/s 需要哪些条件？',40,700,INK)
    label(56,110,'单栈 512 GiB   /   16 通道   /   互异 4 KiB 冷页   /   感测 2 μs   /   每通道 16 bank × 8 独立 plane',23)
    rect(56,140,1388,2,GRID)
    label(56,191,'完整传输窗口',29,700,INK)
    label(56,229,'首发到末收，含流水线填充。单位为 TB/s。',20,400,DIM)
    rect(698,175,2,419,GRID)
    label(742,191,'资源降配后的增量带宽',29,700,INK)
    label(742,229,'192 GB/s 档，每模块 1 → 2 MiB。单位为 TB/s。',20,400,DIM)
    label(62,284,'每模块',21,500,DIM)
    label(415,284,'188 GB/s',21,700,BLUE,'end')
    label(628,284,'192 GB/s',21,700,BLUE,'end')
    for i,n in enumerate((1,2,16,32,128,160)):
        y=326+i*48
        rect(56,y-30,588,1,GRID)
        label(64,y+3,f'{n} MiB',22,500,INK)
        for x,rate in ((415,188),(628,192)):
            a=data['cube'][f'cold-{rate}']['full_by_MiB_per_module'].get(n)
            if a is not None and a>=3:
                rect(x-126,y-23,138,35,'#d9f5eb',5)
            text='—' if a is None else f'{a:.5f}'
            label(x,y+3,text,23,700 if a and a>=3 else 400,GREEN if a and a>=3 else TEXT,'end')
    x0, scale = 954, 117
    label(742,284,'对照配置',19,500,DIM)
    label(1407,284,'模型值',19,500,DIM,'end')
    for i in range(4):
        x=x0+scale*i
        label(x,283,str(i),17,400,DIM,'middle')
        rect(x,296,1,276,GRID)
    names=[('cold','论文配置近似'),('port16','端口在途数 16'),('aligned','每 bank 1 plane'),
           ('tsv32','每路 TSV 32 GB/s'),('strict','同 bank 串行')]
    for i,(arm,title) in enumerate(names):
        row=data['ablations'][arm]
        v=row['delta']
        y=322+56*i
        label(742,y+7,title,20,500,INK)
        rect(x0,y-10,scale*v,20,GREEN if i==0 else BLUE,3)
        if row['paper'] is not None:
            x=x0+scale*row['paper']
            rect(x-2,y-16,4,32,'#b25012')
        label(1420,y+7,f'{v:.4f}',22,600,INK,'end')
    label(56,619,'绿色底纹标出达到 3.00000 的整窗。横线表示未测。',19,400,DIM)
    rect(744,599,4,24,'#b25012')
    label(762,619,'棕色标记为 Zhang 等的模拟值。同 bank 串行为本项目对照。',19,400,DIM)
    rect(56,650,1388,1,GRID)
    label(56,695,'两种计量回答不同问题。左侧包括首次等待，右侧以两次完成时间之差抵消固定开销。',22,500,INK)
    label(56,732,'E037  ·  EventLab 详细读路径  ·  独立 plane 是架构假设，数据仅描述给定的合成负载。',19,400,DIM)
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__ == '__main__':
    print(render(audit()),end='')
