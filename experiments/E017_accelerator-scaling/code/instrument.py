"""Create the E016 method with NVTX boundaries and an untimed locality diagnostic."""
from pathlib import Path
old=Path('experiments/E016_batch-flow/code/bench.py').read_text()
body=old[old.index('    def run(self,lo,b,rep,split):'):old.index('def main(out,smoke):')]
def insert(before,lines):
    global body
    assert body.count(before)==1,before
    body=body.replace(before,lines+'\n'+before)
insert('            r=self.route(lo+j*half,half)',"            push(f'route{j+1}')")
insert('            t0=tick()', "            pop(); push(f'map{j+1}')")
insert('            t1=tick()', "            pop(); push(f'sq{j+1}')")
insert('            routes.append(r)', "            pop()")
insert('        self.ack.fill(0)',"        push('cq')")
insert('        ge,gq,gk=cp.asarray(ends)',"        pop(); push('score')")
insert('        peak=mem()',"""        pop()
        push('hot')
        self.hot_top((t,),(256,),(self.landed,self.query,gm,ge,np.int32(len(h)),partial,self.pos,self.inv,self.slot))
        sync()
        pop()""")
header='''from bench import *
badge=''
def push(tag):
    cp.cuda.nvtx.RangePush(badge+'.'+tag)
def pop():
    cp.cuda.nvtx.RangePop()
class Profile(Bench):
    def __init__(self):
        super().__init__()
        path=HERE.parents[1]/'E008_gpu-single-copy/code/layout.cu'
        src=(FRONTIER/'spann30_query.cu').read_text()+'\\n'+path.read_text()
        old='packed + layout_byte_offset(p, slot)'
        assert src.count(old)>=1
        src=src.replace(old,'packed + (layout_byte_offset(p, slot) & ((1ull<<20)-1))')
        self.hot_top=cp.RawModule(code=src,options=('-std=c++17',)).get_function('indirect_top')
'''
Path(__file__).with_name('marked.py').write_text(header+body)
