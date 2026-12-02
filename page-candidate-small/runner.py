"""Online small graph over a real EventLab subprocess; CPU functional scores only."""
import collections, hashlib, json, subprocess, threading
from pathlib import Path
from fixture import PAGE, decode

class Bridge:
    def __init__(self,binary,pages,sense,reverse,prefix):
        self.stderr=open(str(prefix)+'.stderr','w')
        self.transcript=open(str(prefix)+'.bridge.jsonl','w')
        self.proc=subprocess.Popen([str(binary),str(pages),str(sense),str(int(reverse)),str(prefix)+'.ini'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1)
        self.watchdog=threading.Timer(120,self.proc.kill);self.watchdog.daemon=True;self.watchdog.start()
        self.t=0
        try:self.receive()
        except BaseException:
            self.abort();raise
    def receive(self,closed=False):
        rows=[]
        while True:
            line=self.proc.stdout.readline()
            if not line: raise RuntimeError('bridge EOF; see retained stderr')
            r=json.loads(line);self.transcript.write(json.dumps(r)+'\n');self.transcript.flush();rows.append(r)
            if r['type'] in ('state','closed'):
                self.t=r['t'];return rows
    def command(self,line):
        self.transcript.write(json.dumps({'command':line})+'\n');self.transcript.flush()
        self.proc.stdin.write(line+'\n');self.proc.stdin.flush();return self.receive()
    def close(self):
        self.command('X');self.watchdog.cancel();self.proc.stdin.close()
        if self.proc.wait(timeout=10):raise RuntimeError('bridge close failed')
        self.proc.stdout.close();self.stderr.close();self.transcript.close()
    def abort(self):
        self.watchdog.cancel();self.proc.kill();self.proc.wait();self.proc.stdin.close();self.proc.stdout.close();self.stderr.close();self.transcript.close()

class Run:
    def __init__(self,fixture,backing,binary,prefix,mode,query,beam=8,width=2,r=2,slots=4,cache_pages=3,
                 sense=100000,compute=20000,reverse=False,budget=None,max_reads=128,max_scores=256):
        if mode not in ('A','B','C') or min(beam,width,slots,cache_pages,compute,sense)<1 or r<0:
            raise ValueError('invalid search/resource parameter')
        self.f=fixture;self.blob=backing;self.prefix=Path(prefix);self.mode=mode;self.q=query
        self.beam=beam;self.width=width;self.r=r;self.slots=slots;self.cache_pages=cache_pages
        self.compute=compute;self.reverse=reverse;self.max_reads=max_reads;self.max_scores=max_scores;self.scored=0
        # Logical fixed arrays, not Python process RSS: score/flags/activated adjacency,
        # query, page mappings/directory, frontier, bounded request and task descriptors.
        self.fixed=fixture['n']*64+len(fixture['pages'])*32+beam*16+slots*64+256
        self.limit=budget if budget is not None else self.fixed+(slots+cache_pages)*(PAGE+128)
        if self.limit<self.fixed:raise ValueError('budget below fixed state')
        self.bridge=Bridge(binary,len(fixture['pages']),sense,reverse,prefix)
        self.events=[];self.pending={};self.tasks=[];self.cache=collections.OrderedDict()
        self.active={};self.expanded=set();self.frontier=[];self.candidates=[];self.nextid=1000
        self.epoch=0;self.required=set(fixture['seeds'][i]//2 for i in range(len(fixture['seeds'])))
        self.demand_queue=sorted(self.required,reverse=reverse)
        self.spec_queue=[];self.done=False;self.gpu_free=self.bridge.t;self.peak=0
        self.delivered=0;self.readbytes=0;self.activated_pages=set();self.c_done=None
        self.log('config',mode=mode,query=query,beam=beam,width=width,r=r,slots=slots,
                 cache_pages=cache_pages,max_reads=max_reads,max_scores=max_scores,fixed=self.fixed,budget=self.limit,sense=sense,compute=compute,reverse=reverse)
        self.log('epoch',epoch=0,selected=[],demand=sorted(self.required))
        self.add_specs(sorted(self.required))
    def log(self,event,**kw):
        self.events.append(dict(event=event,t=self.bridge.t,**kw))
    def usage(self):
        frames=len(self.pending)+len(self.tasks)
        used=self.fixed+(frames+len(self.cache))*(PAGE+128)
        if frames>self.slots:raise RuntimeError('frame cap exceeded')
        if len(self.cache)>self.cache_pages:raise RuntimeError('cache cap exceeded')
        if used>self.limit:raise RuntimeError('budget exceeded')
        self.peak=max(self.peak,used)
        self.log('budget',used=used,frames=frames,cached=len(self.cache))
    def add_specs(self,pages):
        if self.mode=='A':return
        for p in pages:
            for target in self.f['directory'][p][:self.r]:
                if target not in self.required and target not in self.activated_pages and target not in [x[0] for x in self.spec_queue]:
                    self.spec_queue.append((target,p))
    def evict(self):
        # Required scored blocks are pinned until the epoch commits.
        for p in list(self.cache):
            if p not in self.required or p in self.activated_pages:
                del self.cache[p];self.log('evict',page=p);return True
        return False
    def issue(self):
        if self.done:return
        busy={x['page'] for x in self.pending.values()}|{x['page'] for x in self.tasks}
        for p in list(self.demand_queue):
            if p in self.cache or p in busy:self.demand_queue.remove(p)
        # Demands always precede speculation. Cached demands get logical activation later.
        while len(self.pending)+len(self.tasks)<self.slots:
            if self.demand_queue:p=self.demand_queue[0];kind='demand';source=None
            elif self.spec_queue:
                p,source=self.spec_queue[0];kind='spec'
                if p in busy or p in self.cache or p in self.activated_pages:
                    self.spec_queue.pop(0);continue
            else:break
            if kind=='spec' and sum(x['kind']=='spec' for x in list(self.pending.values())+self.tasks)>=max(1,self.slots//2):break
            while self.fixed+(len(self.pending)+len(self.tasks)+len(self.cache)+1)*(PAGE+128)>self.limit:
                if not self.evict():return
            if self.readbytes//PAGE>=self.max_reads:raise RuntimeError('read budget exhausted')
            rid=self.nextid
            response=self.bridge.command(f'I {rid} {p}')
            receipt=next(x for x in response if x['type']=='admission')
            if not receipt['accepted']:return
            self.nextid+=1
            if kind=='demand':self.demand_queue.pop(0)
            else:self.spec_queue.pop(0)
            self.pending[rid]=dict(page=p,kind=kind,source=source,epoch=self.epoch,address=receipt['address'])
            busy.add(p);self.readbytes+=PAGE
            self.log('issue',id=rid,page=p,kind=kind,source=source,epoch=self.epoch,
                     known=self.bridge.t,not_before=receipt['not_before'],address=receipt['address'],bytes=PAGE)
            self.usage()
    def collect(self,rows):
        for row in rows:
            if row['type']!='complete':continue
            job=self.pending.pop(row['id']);p=job['page']
            if row['page']!=p:raise RuntimeError('wrong completion page')
            self.log('complete',id=row['id'],page=p,at=row['t'])
            # Actual backing bytes obtained by the *submitted physical address*.
            physical=job['address']//PAGE
            backing=self.physical_blob
            data=backing[physical*PAGE:(physical+1)*PAGE]
            records=decode(data)
            start=max(self.bridge.t,self.gpu_free);end=start+self.compute
            self.gpu_free=end
            self.tasks.append(dict(**job,id=row['id'],data=data,records=records,start=start,end=end))
            self.delivered+=PAGE
            self.log('visible',id=row['id'],page=p,sha256=hashlib.sha256(data).hexdigest(),bytes=PAGE)
            self.log('score_start',id=row['id'],page=p,start=start,end=end)
            self.usage()
    def score_due(self):
        due=sorted([x for x in self.tasks if x['end']<=self.bridge.t],key=lambda x:(x['end'],x['id']))
        for job in due:
            self.tasks.remove(job);p=job['page'];scores=[]
            for node,vec,edges in job['records']:
                # Exact integer fixture arithmetic represented by FP32 inputs.
                d=sum((float(x)-float(y))**2 for x,y in zip(vec,self.q))
                scores.append([node,d,list(edges)])
            self.scored+=len(scores)
            if self.scored>self.max_scores:raise RuntimeError('score budget exhausted')
            self.log('score',id=job['id'],page=p,kind=job['kind'],scores=scores)
            while len(self.cache)>=self.cache_pages:
                if not self.evict():
                    # Spill is NOT free: retain scored frame until commit permits eviction.
                    raise RuntimeError('all score cache entries pinned')
            self.cache[p]=dict(scores=scores,kind=job['kind'],id=job['id'])
            if not self.done and p in self.required and p not in self.activated_pages:
                self.activate(p,'demand')
            self.usage()
    def activate(self,p,reason):
        item=self.cache[p]
        new=[]
        for i,d,edges in item['scores']:
            if i not in self.active:
                self.active[i]=(d,edges);new.append(i);self.candidates.append(i)
        self.activated_pages.add(p)
        self.log('activate',page=p,reason=reason,ids=new,epoch=self.epoch)
    def commit(self):
        if self.done or not all(p in self.cache or p in self.activated_pages for p in self.required):return False
        for p in sorted(self.required):
            if p not in self.activated_pages:self.activate(p,'demand')
        if self.mode=='C':
            for p in sorted(self.cache):
                if p not in self.activated_pages:self.activate(p,'eager')
        # Incremental bounded pool: previously dropped candidates do not re-enter.
        self.frontier=sorted(set(self.frontier+self.candidates),key=lambda i:(self.active[i][0],i))[:self.beam]
        self.candidates=[]
        selected=[i for i in self.frontier if i not in self.expanded][:self.width]
        self.log('decision',epoch=self.epoch,frontier=self.frontier[:],selected=selected)
        if not selected:
            self.done=True;self.c_done=self.bridge.t;self.required=set();self.demand_queue=[];self.spec_queue=[]
            self.log('query_done',ids=self.frontier[:3],expanded=sorted(self.expanded))
            return True
        self.expanded.update(selected)
        new=set()
        for i in selected:
            for j in self.active[i][1]:
                if j not in self.active:new.add(j//2)
        self.epoch+=1;self.required=new
        self.demand_queue=sorted(new,reverse=self.reverse)
        self.spec_queue=[];self.add_specs(sorted(new))
        self.log('epoch',epoch=self.epoch,selected=selected,demand=sorted(new))
        return True
    def execute(self):
        chunks=[self.blob[i:i+PAGE] for i in range(0,len(self.blob),PAGE)]
        self.physical_blob=b''.join(reversed(chunks)) if self.reverse else self.blob
        try:
            for guard in range(10000):
                self.score_due()
                while self.commit():pass
                self.issue()
                if self.done and not self.pending and not self.tasks:
                    self.usage();self.bridge.close()
                    self.log('drained',read_bytes=self.readbytes,delivered_bytes=self.delivered,peak=self.peak,
                             query_done=self.c_done,expanded_count=len(self.expanded))
                    return self.events
                future=[x['end'] for x in self.tasks if x['end']>self.bridge.t]
                if future:rows=self.bridge.command(f'A {min(future)}')
                elif self.pending:rows=self.bridge.command('A 0')
                else:raise RuntimeError('host deadlock')
                self.collect(rows)
            raise RuntimeError('step guard exceeded')
        finally:
            Path(str(self.prefix)+'.trace.json').write_text(json.dumps(self.events,indent=2)+'\n')
            if self.bridge.proc.poll() is None:self.bridge.abort()
