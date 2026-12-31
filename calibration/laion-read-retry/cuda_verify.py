"""Live LAION searches using full original-address HBF returns after staged read retry."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import cupy as cp
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import PAGE,cap_address_space,decode,sha256,trace_counts,write_corpus_image
from hbf_ftl_cuda_closure import CheckedEndpoint
from hbf_ftl_cuda_original_sample import CudaReturns,TimedAddressMedia
ARMS=("ivf","graph-exact")


class FailedPage(Exception):
    pass


class Server(TimedAddressMedia):
    def __init__(self,binary,files,target,profile,trace,checksums):
        image,payload=files
        command=[str(binary),str(image),"--ftl","0","2","2","2720000","20000000","100000000","1","--pool","3"]
        if profile!="off":
            command.extend(["--read-fault",str(target),"1","retry","2","--read-retry-budget",
                           "1" if profile=="exhausted" else "2"])
        env={k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
        env.update(HBF_PAYLOAD_IMAGE=str(payload),HBF_FTL_TRACE=str(trace))
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                     text=True,env=env,preexec_fn=cap_address_space)
        self.payload=True
        self.arrivals=[]
        self.now=self.senses=self.requests=0
        self.target,self.checksums,self.errors=target,checksums,[]
        self.rounds=[]

    def fetch_pages(self,pages,offset,size):
        assert offset==0 and size==PAGE and len(set(pages))==len(pages)
        before=self.now
        self.send(f"READ bank {len(pages)} "+" ".join(f"{p*PAGE} {PAGE}" for p in pages))
        result={}
        pending=set(pages)
        observations=[]
        for _ in pages:
            tag,address,count,tick,field=self.receive()
            address,count,tick=map(int,(address,count,tick))
            page,offset=divmod(address,PAGE)
            assert offset==0 and count==PAGE and tick>=self.now and page in pending
            pending.remove(page)
            if tag=="PAGE-ERROR":
                assert page==self.target and field=="ReadRetryBudgetExhausted"
                self.errors.append(dict(page=page,reason=field,tick=tick))
                observations.append([page,tick,field])
            else:
                assert tag=="PAGE"
                result[page]=bytes.fromhex(field)
                assert len(result[page])==PAGE
                digest=hashlib.sha256(result[page]).hexdigest()
                assert digest==self.checksums[page]
                observations.append([page,tick,digest])
            self.now=tick
        tag,tick,senses,_,_,peak=self.receive()
        assert tag=="READ" and int(tick)==self.now and 0<int(peak)<=8 and not pending
        self.senses+=int(senses)
        self.requests+=len(pages)
        self.rounds.append(dict(before=before,end=self.now,observations=observations))
        if self.errors:
            raise FailedPage(self.errors[-1]["reason"])
        return result

    def recovery(self):
        self.send("READ-RECOVERY")
        tag,*v=self.receive()
        assert tag=="READ-RECOVERY" and len(v)==6
        return list(map(int,v))


def fixture(args,arm):
    path=args.ref/f"{arm}-resident.json.gz"
    plan=json.load(gzip.open(path,"rt"))
    checksums={int(k):v for k,v in plan.pop("payload_sha256").items()}
    plan["beam"]=[(tuple(r),tuple(keys)) for r,keys in plan["beam"]]
    return plan,checksums


def evaluate(args,arm,profile,host,plan,truth,query):
    g=args.archive/"graph-v1"
    endpoint=CheckedEndpoint(args.archive,g,arm,1,40,24,g/"native256.so",None)
    endpoint.base=None
    endpoint.graph_trace=[]
    answer=None
    start=host.now
    order_changes=0
    try:
        with tempfile.TemporaryFile(mode="w+") as out:
            delivery=CudaReturns(host,0,plan,host.checksums,out)
            assert delivery.payload and endpoint.base is None and endpoint.physical_slots is None
            try:
                answer,times=endpoint.batch(query,delivery,False)
            except FailedPage:
                assert profile=="exhausted" and host.errors and answer is None
                assert delivery.round_number==0 and delivery.page_reads==0
            else:
                assert profile!="exhausted" and not host.errors
                assert next(delivery.rounds,None) is None and next(delivery.gaps,None) is None
                assert endpoint.graph_trace==plan["beam"]
                assert answer[0].tolist()==truth.tolist()==plan["answer"]
                answer=answer[0].tolist()
            if arm=="ivf":
                live=endpoint.hids[0].tolist()
                assert sorted(live)==sorted(plan["candidates"])
                order_changes=sum(a!=b for a,b in zip(live,plan["candidates"],strict=True))
            end=host.now
            host.command("DRAIN")
            rec=host.recovery()
            mapping=host.mapping(plan["target"])
            assert mapping==(0,*decode(plan["target"]))
            count=host.counts()
            assert not count["inflight"] and not count["refreshes"]
            if profile=="off": assert rec==[0]*6
            else:
                assert rec[:5]==[2,2,2 if profile=="retry" else 1,0,0]
            if profile=="exhausted": assert len(host.errors)==1
            return dict(top10=answer,query_start_ps=start,response_to_answer_or_error_ps=end-start,
                        simulated_media_ps=sum(r["end"]-r["before"] for r in host.rounds),
                        first_group_ps=host.rounds[0]["end"]-host.rounds[0]["before"],
                        rounds_scored=delivery.round_number,wire_rounds=len(host.rounds),
                        cuda_pages_consumed=delivery.page_reads,wire_valid_pages=host.requests-len(host.errors),
                        wire_errors=host.errors,recovery=rec,physical=host.physical_counts(),
                        ftl=count,final_map=mapping,live_ivf_position_changes=order_changes)
    finally:
        endpoint.close()


def audit(trace,out,threshold,record,target):
    physical,pressure=trace_counts(trace,0)
    assert physical==record["physical"] and not pressure["migration_commits"]
    stages={}
    target_senses=[]
    target_phys=tuple(decode(target))
    with trace.open("rb") as src,gzip.open(out,"wb",compresslevel=2) as dst:
        for line in src:
            f=line.split()
            if f[0] in (b"READ-FAULT",b"READ-ERROR-HOST",b"SUPPLEMENTAL-SENSE") or f[:2]==[b"NAND",b"retry-sense"]:
                stages.setdefault(f[0].decode() if f[0]!=b"NAND" else "NAND retry-sense",[]).append([x.decode() for x in f[1:]])
            if f[:2]==[b"NAND",b"sense-issue"] and tuple(map(int,f[4:9]))==target_phys:
                target_senses.append(int(f[2]))
            if f[0]!=b"WIRE" or (len(f)==11 and int(f[-1])!=0):
                dst.write(line)
    assert len(stages.get("READ-FAULT",[]))==record["recovery"][0]
    assert len(stages.get("NAND retry-sense",[]))==record["recovery"][2]
    return dict(target_sense_issue_ps=target_senses,events=stages,evidence_sha256=sha256(out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("server","archive","out"):p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument("--ref",type=Path,default=ROOT/"calibration/laion-cecc")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    base_path=args.archive/"data/base.npy"
    base=np.load(base_path,mmap_mode="r")
    assert base.shape==(1_000_000,512) and base.dtype==np.float32
    g=args.archive/"graph-v1"
    query=np.load(g/"query.npy",mmap_mode="r")[:1]
    truth=np.load(g/"truth.npy",mmap_mode="r")[0]
    result=dict(binary_sha256=sha256(args.server),base_sha256=sha256(base_path),native_sha256=sha256(g/"native256.so"),
                qid=0,truth=truth.tolist(),gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),cases={})
    plans={arm:fixture(args,arm) for arm in ARMS}
    cases=[(a,v) for a in ARMS for v in ("off","retry")]+[("ivf","exhausted")]
    with tempfile.TemporaryDirectory() as scratch,(args.archive/"hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        scratch=Path(scratch)
        files=write_corpus_image(scratch,base,base_path)
        for begin in range(0,len(cases),3):
            group=cases[begin:begin+3]
            with ExitStack() as stack:
                servers={}
                for arm,profile in group:
                    plan,checksums=plans[arm]
                    pref=arm+"-"+profile
                    path=scratch/(pref+".trace")
                    servers[pref]=stack.enter_context(Server(args.server,files,plan["target"],profile,path,checksums))
                for arm,profile in group:
                    pref=arm+"-"+profile
                    host=servers[pref]
                    assert host.receive()==["READY","8"]
                    print(pref,"ready",flush=True)
                    plan,_=plans[arm]
                    record=evaluate(args,arm,profile,host,plan,truth,query)
                    record.update(target=plan["target"],reference_sha256=sha256(args.ref/(arm+"-resident.json.gz")))
                    dest=args.out/(pref+"-pages.json.gz")
                    with gzip.open(dest,"wt",compresslevel=2) as out:
                        json.dump(host.rounds,out,separators=(",",":"))
                    record["pages_sha256"]=sha256(dest)
                    result["cases"][pref]=record
                    print(pref,record["recovery"],record["physical"],flush=True)
        for arm,profile in cases:
            pref=arm+"-"+profile
            result["cases"][pref]["trace"]=audit(scratch/(pref+".trace"),args.out/(pref+".trace.gz"),0,
                                                  result["cases"][pref],plans[arm][0]["target"])
    result["wall_seconds"]=monotonic()-start
    assert result["binary_sha256"]==sha256(args.server)
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
