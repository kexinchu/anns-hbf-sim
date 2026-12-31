"""Replay two original q0 CUDA traces with a block-local wordline disturbance profile."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests'))
sys.path.insert(0,str(ROOT/'calibration/laion-query-arrivals'))
from replay import delivered_scores
from hbf_ftl_address_layout import AddressMedia,PAGE,cap_address_space,decode,sha256,trace_counts,write_corpus_image

CASES=('off','linear','reversed')
ARMS=('ivf','graph-exact')
THRESHOLD=4
TOTAL_PAGES=500000
STRIDE=64


def lines(name):
    if name=='linear': return [i//4 for i in range(256)]
    assert name=='reversed'
    return [int(f'{i//4:06b}'[::-1],2) for i in range(256)]


def write_profile(path,name):
    rows=['threshold 4','self 0','adjacent 2','other 0','map']
    rows.extend(f'{i} 0 {v}' for i,v in enumerate(lines(name)))
    path.write_text('\n'.join(rows)+'\n')


class Server(AddressMedia):
    def __init__(self,server,files,mapping_file,trace):
        pages,payload=files
        command=[str(server),str(pages),'--ftl','0','2','2','2720000','20000000','100000000','1','--pool','3']
        if mapping_file: command+=['--wordline-profile',str(mapping_file)]
        env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
        env.update(HBF_PAYLOAD_IMAGE=str(payload),HBF_FTL_TRACE=str(trace))
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                      text=True,env=env,preexec_fn=cap_address_space)
        self.now=self.senses=self.requests=0
        self.payload=True
        self.arrivals=[]
        try: assert self.receive()==['READY','8']
        except BaseException:
            self.process.kill()
            self.process.wait()
            raise

    def receive(self):
        fields=super().receive()
        if fields[0]=='PAGE': self.arrivals.append((int(fields[1])//PAGE,int(fields[3])))
        return fields

    def wl(self):
        self.send('WL-DISTURB')
        tag,*values=self.receive()
        assert tag=='WL-DISTURB' and len(values)==6
        return dict(zip(('threshold','observations','foreground','copy','commits','peak'),map(int,values),strict=True))


def search(arm,host,plan,base,query,graph,truth,pages_path):
    keys=[]
    scores={}
    seen=set()
    expanded=set()
    rounds=[]
    gaps=iter(plan['cuda_wait_ps'])
    host.command('BEGIN')
    host.wait_gap(gaps)
    with gzip.open(pages_path,'wt') as log:
        log.write('round\toriginal_page\tready_ps\tsha256\n')
        for r,group in enumerate(plan['groups']):
            host.wait_gap(gaps)
            if arm=='ivf':
                candidates=plan['candidates']
            else:
                if r==0:
                    candidates=sorted((i*488009+586453)%1_000_000 for i in range(128))
                else:
                    parents=[i for i in keys if i not in expanded][:2]
                    expanded.update(parents)
                    candidates=sorted(set(map(int,graph[parents].ravel()))-seen)
                expected,beam=plan['beam'][r]
                flagged=[i|((1<<30) if i in expanded else 0) for i in keys]
                flagged.extend([2**31-1]*(256-len(flagged)))
                assert candidates==expected and beam==flagged,('generated frontier',r)
                seen.update(candidates)
            assert {i//2 for i in candidates}==set(group)
            host.arrivals=[]
            offered=host.now
            got=host.fetch_pages(group,0,PAGE)
            assert len(got)==len(group) and len(host.arrivals)==len(group)
            for page,ready in host.arrivals:
                data=got[page]
                digest=hashlib.sha256(data).hexdigest()
                assert data==base[2*page:2*page+2].tobytes() and digest==plan['payload_sha256'][str(page)]
                log.write(f'{r}\t{page}\t{ready}\t{digest}\n')
            scores.update(delivered_scores(candidates,got,query))
            keys=sorted(scores,key=lambda i:(scores[i],i))[:256]
            rounds.append(dict(round=r,pages=len(group),offered_ps=offered,last_ps=host.now))
            host.wait_gap(gaps)
            if arm=='graph-exact':host.wait_gap(gaps)
    if arm=='graph-exact':host.wait_gap(gaps)
    assert next(gaps,None) is None and keys[:10]==plan['answer']==truth.tolist()
    return dict(rounds=rounds,answer=keys[:10],checked_pages=sum(r['pages'] for r in rounds),response_ps=host.now,
                media_ps=sum(r['last_ps']-r['offered_ps'] for r in rounds))


def prefix(logical):
    return min(256,1+(TOTAL_PAGES-1-logical)//STRIDE)


def block_id(ch,die,bank,block):
    return ch+2*bank+32*die+64*256*block


def audit(path,profile,shadow=False):
    """Recompute all victim scores on physical NAND epochs from read, erase and publication events."""
    mapping=lines(profile)
    scores={}
    crossed=set()
    owner={}
    moving={}
    expected={}
    read_count=peak=commits=programs=0
    transitions=Counter()
    seen_logical=[]
    with gzip.open(path,'rt') as stream:
        for text in stream:
            f=text.split()
            if f[0]=='RESERVE':
                first,old,new,_=map(int,f[1:])
                lane=decode(first)[:2]
                assert lane not in moving
                moving[lane]=(first,old,new)
            elif f[0]=='COMMIT':
                first,_,_=map(int,f[1:])
                old_logical,old,new=moving.pop(decode(first)[:2])
                assert old_logical==first and owner.get(old,old)==first
                owner.pop(old,None)
                owner[new]=first
                commits+=1
            elif f[:2]==['NAND','program-finish']:
                programs+=1
            elif f[:2]==['NAND','erase-finish']:
                key=block_id(*map(int,f[4:8]))
                crossed.discard(key)
                scores.pop(key,None)
            elif f[:2]==['NAND','sense-issue']:
                tick=int(f[2])
                ch,die,bank,block,page=map(int,f[4:9])
                key=block_id(ch,die,bank,block)
                first=owner.get(key,key)
                lane=ch,die
                if lane in moving:
                    assert moving[lane][:2]==(first,key)
                size=prefix(first)
                assert 0<=page<size
                victim=scores.setdefault(key,{v:0 for v in mapping[:size]})
                for wl in (mapping[page]-1,mapping[page]+1):
                    if wl in victim:victim[wl]+=2
                peak_here=max(victim.values())
                read_count+=1
                peak=max(peak,peak_here)
                if peak_here>=THRESHOLD and key not in crossed:
                    crossed.add(key)
                    role='copy' if lane in moving else 'foreground'
                    transitions[role]+=1
                    seen_logical.append(first)
                    expected[tick,key,page]=(first,peak_here,role,{v for v,s in victim.items() if s==peak_here})
            elif f[0]=='WL-CROSS':
                logical,key,page,domain,wl,value=map(int,f[1:7])
                role,tick=f[7],int(f[8])
                first,peak_here,want_role,victims=expected.pop((tick,key,page))
                assert (first,peak_here,domain,role)==(logical,value,0,want_role) and wl in victims
    assert not moving and (shadow or not expected)
    return dict(threshold=THRESHOLD,observations=read_count,foreground=transitions['foreground'],
                copy=transitions['copy'],commits=commits,peak=peak),seen_logical,programs


def run_case(item):
    server,archive,refs,work,out,arm,case=item
    start=monotonic()
    name=arm+'-'+case
    print(name,'initializing',flush=True)
    base=np.load(archive/'data/base.npy',mmap_mode='r')
    graph=np.load(archive/'graph-v1/graph.npy',mmap_mode='r')
    query=np.load(archive/'graph-v1/query.npy',mmap_mode='r')[0]
    truth=np.load(archive/'graph-v1/truth.npy',mmap_mode='r')[0]
    ref=refs/(arm+'-resident.json.gz')
    plan=json.load(gzip.open(ref,'rt'))
    trace=work/(name+'.trace')
    trace_file=out/(name+'.events.gz')
    page_file=out/(name+'-pages.tsv.gz')
    profile=None if case=='off' else out/(case+'.profile')
    with Server(server,(work/'full.pages',work/'full.payload'),profile,trace) as host:
        rec=search(arm,host,plan,base,query,graph,truth,page_file)
        before=host.now
        host.command('DRAIN')
        rec.update(drain_ps=host.now-before,ftl=host.counts(),physical=host.physical_counts(),pool=host.inventory(),
                   wl=host.wl() if profile else None)
        assert rec['pool']['live']==1984 and rec['pool']['free']==12 and rec['pool']['reserved']==0
    with trace.open('rb') as src,gzip.open(trace_file,'wb',compresslevel=2) as dst:
        for line in src:
            if line.startswith((b'NAND sense-issue ',b'NAND erase-finish ',b'NAND program-finish ',
                                b'RESERVE ',b'START ',b'COMMIT ',b'WL-CROSS ')):
                dst.write(line)
    counts,pressure=trace_counts(trace_file,0)
    assert counts==rec['physical'] and pressure['migration_commits']==rec['ftl']['refreshes']
    trace.unlink()
    if profile:
        tally,blocks,programs=audit(trace_file,case)
        assert tally==rec['wl'] and programs==rec['ftl']['programs']
        rec.update(crossed_logical_blocks=blocks,profile_sha256=sha256(profile))
    else:
        assert not rec['ftl']['refreshes']
        rec['fixed_no_maintenance_projections']={m:audit(trace_file,m,shadow=True)[0] for m in CASES[1:]}
    rec.update(events=trace_file.name,events_sha256=sha256(trace_file),pages=page_file.name,
               pages_sha256=sha256(page_file),reference_sha256=sha256(ref),wall_s=round(monotonic()-start,3))
    (out/(name+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print(name,'done',rec['wl'],rec['media_ps'],flush=True)
    return name,rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('server',type=lambda s:Path(s).resolve())
    p.add_argument('archive',type=lambda s:Path(s).resolve())
    p.add_argument('out',type=lambda s:Path(s).resolve())
    p.add_argument('--ref',type=Path,default=ROOT/'calibration/laion-cecc')
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for case in CASES[1:]:write_profile(args.out/(case+'.profile'),case)
    start=monotonic()
    binary_hash=sha256(args.server)
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp)
        bp=args.archive/'data/base.npy'
        base=np.load(bp,mmap_mode='r')
        assert base.shape==(1_000_000,512) and base.dtype==np.float32
        write_corpus_image(work,base,bp)
        jobs=[(args.server,args.archive,args.ref,work,args.out,arm,case) for arm in ARMS for case in CASES]
        with ProcessPoolExecutor(max_workers=args.jobs) as workers:
            rows=dict(workers.map(run_case,jobs))
    assert binary_hash==sha256(args.server)
    result=dict(server_sha256=binary_hash,base_sha256=sha256(bp),query=0,
                profiles=dict(threshold=4,self_weight=0,adjacent_weight=2,other_weight=0,lines=64,domain=0),
                wall_s=monotonic()-start,records={k:{s:v for s,v in r.items() if s not in ('rounds','crossed_logical_blocks')}
                                                    for k,r in rows.items()})
    (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
