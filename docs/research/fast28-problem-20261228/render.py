"""Render a bilingual review copy using only system fonts, Cairo and Pango."""
import ctypes as c
from pathlib import Path
import re

P, D, I, S = c.c_void_p, c.c_double, c.c_int, c.c_char_p
def lib(name):
    return c.CDLL('lib' + name)
def func(library, name, result, *args):
    f = getattr(library, name)
    f.restype, f.argtypes = result, args
    return f
ca, pg, pc, go = map(lib, ['cairo.so.2','pango-1.0.so.0','pangocairo-1.0.so.0','gobject-2.0.so.0'])
newpdf = func(ca,'cairo_pdf_surface_create',P,S,D,D)
context = func(ca,'cairo_create',P,P)
select = func(ca,'cairo_set_source_rgb',None,P,D,D,D)
rect = func(ca,'cairo_rectangle',None,P,D,D,D,D)
fill = func(ca,'cairo_fill',None,P)
move = func(ca,'cairo_move_to',None,P,D,D)
show = func(ca,'cairo_show_page',None,P)
finish = func(ca,'cairo_surface_finish',None,P)
end = func(ca,'cairo_destroy',None,P)
destroy = func(ca,'cairo_surface_destroy',None,P)
layout = func(pc,'pango_cairo_create_layout',P,P)
draw = func(pc,'pango_cairo_show_layout',None,P,P)
font = func(pg,'pango_font_description_from_string',P,S)
font_size = func(pg,'pango_font_description_set_absolute_size',None,P,D)
font_free = func(pg,'pango_font_description_free',None,P)
font_set = func(pg,'pango_layout_set_font_description',None,P,P)
width = func(pg,'pango_layout_set_width',None,P,I)
set_text = func(pg,'pango_layout_set_text',None,P,S,I)
size = func(pg,'pango_layout_get_size',None,P,c.POINTER(I),c.POINTER(I))
unref = func(go,'g_object_unref',None,P)
navy,teal,gray,hair,shade,black = ('173250','007368','42576A','CCD9DF','EFF6F5','142638')
sans='Noto Sans CJK SC'
serif='Liberation Serif'
def rgb(color):
    select(cr,*(x/255 for x in bytes.fromhex(color)))
def box(x,y,w,h,color):
    rgb(color)
    rect(cr,x,y,w,h)
    fill(cr)
def words(x,y,s,pt=11,color=navy,f=sans,w=516,paint=True):
    lay=layout(cr)
    desc=font(f.encode())
    font_size(desc,pt*1024)
    font_set(lay,desc)
    font_free(desc)
    width(lay,round(w*1024))
    s=re.sub(r"(\d) (KiB|GiB|MB|GB|TB/s|TB)\b", r"\1" + chr(160) + r"\2", s)
    set_text(lay,s.encode(),-1)
    a,b=I(),I()
    size(lay,c.byref(a),c.byref(b))
    if paint:
        rgb(color)
        move(cr,x,y)
        draw(cr,lay)
    unref(lay)
    return b.value/1024

def print_pages(out, pages):
    global cr
    pdf=newpdf(out.encode(),612,842)
    cr=context(pdf)
    for page,(title,hook,rows,note) in enumerate(pages,1):
        box(0,0,612,4,teal)
        words(43,25,'FAST ’28     /     GPU · HBM · HBF     /     ANNS',9,teal,sans+' Bold')
        words(462,25,'逐句审阅    •    待确认',9,gray,w=130)
        words(42,46,title,20,navy,sans+' Bold')
        words(43,86,hook,10.5,gray,w=526)
        def drawrow(y,r,paint):
            idx,heading,en,zh,old,why=r
            if paint:
                box(43,y,525,.65,hair)
                words(43,y+6,idx,11,teal,sans+' Bold',w=35)
                words(86,y+6,heading,11,teal,sans+' Bold',w=475)
            y+=31
            for eng,cn in zip(en,zh):
                span=450 if words(86,y,eng,12.7,black,serif,w=484,paint=False)>17 else 484
                y+=words(86,y,eng,12.7,black,serif,w=span,paint=paint)+2
                span=484
                if words(86,y,cn,10.4,navy,sans,w=span,paint=False)>18:
                    span=392
                y+=words(86,y,cn,10.4,navy,sans,w=span,paint=paint)+6
            for txt,pt,col,face,space in [('原文    '+old,9.1,gray,sans,2),('修改    '+why,9.1,teal,sans,4)]:
                y+=words(86,y,txt,pt,col,face,w=484,paint=paint)+space
            return y
        h=sum(drawrow(0,row,False) for row in rows)
        slack=(628-h)/len(rows)
        print(page, len(rows),h,slack)
        y=119
        for r in rows:
            y=drawrow(y,r,True)+max(slack,0)
        if y>750:
            raise ValueError((page,y))
        box(43,758,525,44,shade)
        assert words(54,764,note,9.4,navy,w=505)<=35
        words(43,811,'供作者讨论    /    所有条目均未写入论文',8.8,gray)
        words(521,811,f'{page:02}   /   {len(pages):02}',8.8,teal,sans+' Bold',w=50)
        show(cr)
    end(cr)
    finish(pdf)
    destroy(pdf)
from pathlib import Path
paper=Path('../../../paper')
meta=[
 ('notes.tex',18,'How many queries per second can a GPU sustain at a target recall and response time when the vectors exceed its HBM budget?', '把召回和尾延迟放在服务层面。用稳定吞吐定义目标。','在线目标'),
 ('notes.tex',28,'One billion vectors (projection) & 1.024 TB', '补齐维数和精度，用容量算例说明规模。','容量推算'),
 ('writing.md',26,'本文先研究候选筛选后用原向量评分的路径。','先说明谁做精排，读者才知道为什么要传回原向量。','路径选择'),
 ('README.md',68,'同批多个查询共享一页时，只发一次请求并保留查询归属。','按同一配置折算整页回传量，让读者看见传输需求。','工作页 A、B'),
 ('notes.tex',66,'A stack of NAND dies with a base die that exposes parallel channels','说明何种请求能利用并行通道，避免从容量直接推断吞吐。','OCP §4.1'),
 ('notes.tex',86,'Read a frontier, inspect neighbors, then choose the next frontier.','直说下次读什么依赖上次读到了什么。','BANG'),
 ('notes.tex',91,'How much space must the GPU reserve to accept the selected pages?','说明整批接收的空间代价，9.56 GiB 是该实现的总需求。','工作页 A'),
 ('writing.md',65,'已研究 HBF 向量检索，在靠近 HBF 处精排','交代已有成果，明确哪些技术已有先例。','先前工作'),
 ('notes.tex',61,'A larger index leaves less room for incoming pages at the same memory budget.','把少读页的好处与空间代价放在一起。','设计取舍'),
 ('writing.md',44,'最后一个使用者读完后才能覆盖这块空间。','从提交讲到最后一次评分，明确安全复用的条件。','执行约束'),
 ('notes.tex',113,'How long are reads blocked by live data in the return buffers?', '说明即使地址已知，接收空间也可能限制并行读取。','带宽限制'),
 ('README.md',21,'等槽占无载荷回传时间的 81.30%，占总时间的 21.69%','保留一个分母，写明来自另一组流水模拟。','工作页 C'),
 ('writing.md',19,'显存受限时，按查询完成时间联合分配索引和接收区、决定发页时机，有机会优于分别追求最少读页或最高设备带宽。','把创新主张收敛为两个可调决策，比较联合与分别调优。','待验证'),
 ('README.md',71,'存储管理负责读计数、刷新迁移、版本切换与旧块回收。','先交代读干扰风险和刷新目的，避免读者把刷新理解为更新索引。','OCP §11.5'),
 ('refresh.md',27,'每代读额度须覆盖未确认读、本批新读和迁出源读。','说明模型为何要在到达阈值前为迁移预留读取次数。','迁移模型'),
 ('refresh.md',11,'简单地给前台读更高优先级，解决不了这个冲突。','把同一裸片的发令限制与查询等待联系起来。','OCP §11.5'),
]
sections=[
 (1,4,'为什么向量检索需要高带宽','向量库的大小决定需要多少容量。每次查询搬运的数据量和每秒查询数决定带宽需求。','工作页 A、B  ·  1,024 条闭环请求，召回率门槛 95%。9,465.1 页/查询 × 4,096 字节/页 × 26,399 查询/秒 ≈ 1.02 TB/s。这是模拟中的整页回传带宽。'),
 (5,7,'图检索和列表检索各受什么限制','图遍历可能还不知道下一页的地址。列表检索能早些确定地址，却需要接收空间。','对照范围  ·  BANG 和 SPANN 提供两类访问方式。显存数字来自项目的列表实现。整批接收 256 条查询超出配额，因此这个配置没有吞吐数据。'),
 (8,10,'GPU 精排为何改变了显存分配','索引可以帮 GPU 少取一些页。取回的页还要保留到最后一次评分结束。','既有研究  ·  RUMMY §4.3.3、Ko 等 §IV–VII、HAVEN §3.1。对照的是分组、读取依赖与精排位置。文献及引用位置见逐句对照表。'),
 (11,13,'哪些决策值得一起调优','发起一次读取前，GPU 需要知道下一页在哪里，也要为返回的数据留出空间。','工作页 C  ·  相同的 1,024 条请求重放两遍，共 32 批、30 个批间间隔。等缓冲区释放共 11.405 ms，占 52.573 ms 总时间的 21.69%。这段时间不能直接折算为加速。'),
 (14,16,'读刷新怎样影响正在执行的查询','即使应用只读，闪存也可能需要维护。主机要在保护数据的同时，尽快把所需页面交给 GPU。','规范与模型  ·  OCP v0.7.0 §11.5 规定主机的刷新责任和同一裸片的发令限制。迁移及读取次数的核算属于本项目模型。读刷新只占存储管理的一部分。')
]
def read_entries(src):
    value=Path(src).read_text()
    chunks=re.split(r'(?m)^### (\d{2}) · ([^\n]+)\n',value)[1:]
    entries={}
    for ix in range(0,len(chunks),3):
        idx,title,raw=chunks[ix:ix+3]
        pairs=[s.strip() for s in raw.splitlines() if s.strip() and not s.startswith('#')]
        assert len(pairs)>0 and len(pairs)%2==0,(idx,pairs)
        assert all(re.search('[一-龥]',s) for s in pairs[1::2])
        assert all(not re.search('[一-龥]',s) for s in pairs[0::2])
        entries[int(idx)]=(title,pairs)
    return entries
def collect(src):
    entries=read_entries(src)
    assert list(entries)==list(range(1,17))
    pages=[]
    for start,stop,title,hook,footnote in sections:
        rows=[]
        for k in range(start,stop+1):
            heading,lines=entries[k]
            file,line,old,why,tag=meta[k-1]
            source=(paper/file).read_text()
            assert old in ' '.join(source.split()),(k,old)
            assert old[:14] in ' '.join(source.splitlines()[line-1:line+2]),(k,line,old)
            rows.append((f'{k:02d}',heading+'   /   '+file+' · L'+str(line),lines[::2],lines[1::2],old,why))
        pages.append((title,hook,rows,footnote))
    return pages


ocp = 'https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/'
refs = {
    1: '[服务目标与口径](../../../paper/writing.md#L33-L36)',
    2: '[容量表](../../../paper/notes.tex#L23-L34)',
    3: '[精排路径](../../../paper/README.md#L67-L70)',
    4: '[工作页 A、B](../../../paper/working.pdf#page=2) · [同批表和单位](../../../paper/figures/motivation.tex)',
    5: '[OCP §4.1](%s#page=15) · [并行通道](%s#page=17)' % (ocp,ocp),
    6: '[BANG 算法 2](https://arxiv.org/pdf/2401.11324#page=6)',
    7: '[SPANN §3](https://proceedings.neurips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=3) · [工作页 A](../../../paper/working.pdf#page=2)',
    8: '[RUMMY §4.3.3](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf#page=9) · [Ko 等 §IV–VIII](https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf#page=6) · [HAVEN §3.1](https://arxiv.org/html/2603.01175v1#S3.SS1)',
    9: '[显存分配问题](../../../paper/writing.md#L11-L19)',
    10: '[提交与回收](../../../paper/README.md#L69)',
    11: '[批间空档](../../../paper/evidence.md#L26)',
    12: '[工作页 C](../../../paper/working.pdf#page=2) · [时间分母](../../../paper/evidence.md#L26)',
    13: '[原假设](../../../paper/writing.md#L19) · [对照缺口](review.md)',
    14: '[读干扰机理 §2.1](https://arxiv.org/pdf/1805.03283#page=2) · [OCP §11.5](%s#page=118)' % ocp,
    15: '[第 107 批算例](../../../paper/refresh.md#L11-L13) · [有效页迁出约束](../../../paper/refresh.md#L27)',
    16: '[OCP §11.5](%s#page=118) · [调度问题](../../../paper/refresh.md#L27-L29)' % ocp,
}

def export_notes(pages):
    lines = ['# 中英逐句修改对照 · 待作者确认', '',
             '[五页 PDF](review.pdf) · [只看改后句](candidate.md) · [审稿意见和评分](review.md) · [量纲与依据](README.md)', '',
             '每组按工作页或研究笔记的原句、表项或原始问题定位。英文建议下一行是对应中文。部分条目把表格数据写成句子，或补入文献依据。项目里还没有作者完成的引言和背景正文。','']
    for title, hook, rows, note in pages:
        lines += ['## '+title, '',hook,'']
        for idx,heading,eng,cn,old,why in rows:
            k=int(idx)
            file, line, _, _, tag = meta[k-1]
            label=heading.split('   /')[0]
            lines+=['### '+idx+' · '+label, '',
                    f'原文摘录 · [paper/{file} 第 {line} 行](../../../paper/{file}#L{line})',
                    '', '```text',old,'```','','修改建议','','```text']
            for a,b in zip(eng,cn):
                lines.extend([a,b])
            lines+=['```','',why+' '+refs[k],'']
        lines.extend(['> '+note,''])
    Path('changes.md').write_text('\n'.join(lines))

if __name__ == '__main__':
    pages = collect('candidate.md')
    export_notes(pages)
    print_pages('review.pdf',pages)
