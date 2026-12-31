"""Compare same-address and relocated refresh on identical complete bank data and foreground requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
PAGE=4096
STRIDE=64
FIRST=16423


def run(server, tmp):
    addresses=[FIRST+j*STRIDE for j in range(256)]
    records={p:hashlib.shake_256(f"mode-comparison/{p}".encode()).digest(PAGE) for p in addresses}
    listing,image=tmp/"pages",tmp/"data"
    listing.write_text("".join(f"{p}\n" for p in addresses))
    image.write_bytes(b"".join(records.values()))
    script=[f"READ rolling 1 {addresses[3]*PAGE} 64","DRAIN","MAP "+str(addresses[3]),"FTL","RD-PHYS",
            "READ bank 256 "+" ".join(f"{p*PAGE} {PAGE}" for p in addresses),"QUIT"]
    results={}
    for label,extra in (("relocate",[]),("ocp_same_address",["--ocp-block-replay",image])):
        env={k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
        env.update(HBF_PAYLOAD_IMAGE=str(image),HBF_FTL_TRACE=str(tmp/"events"))
        cmd=[server,listing,"--ftl","0","2","2","2720000","20000000","100000000","--pool","2",
             "--cecc-at",str(addresses[3]),"1",*extra]
        proc=subprocess.run(cmd,input="\n".join(script)+"\n",env=env,capture_output=True,text=True,timeout=120)
        assert proc.returncode==0,proc.stderr
        rows=[r.split() for r in proc.stdout.splitlines()]
        readback={}
        for r in rows:
            if r[0]=="PAGE" and r[2]==str(PAGE):
                p=int(r[1])//PAGE
                assert p not in readback
                readback[p]=bytes.fromhex(r[4])
        assert readback==records
        def field(k):
            return list(map(int,next(r for r in rows if r[0]==k)[1:]))
        ev=[r.split() for r in (tmp/"events").read_text().splitlines()]
        commits=[e for e in ev if e[0]=="COMMIT"]
        assert len(commits)==1 and list(map(int,commits[0][1:3]))==[FIRST,1]
        physical=field("RD-PHYS")
        ftl=field("FTL")
        assert ftl[0]==1 and ftl[2:4]==[256,1]
        assert ftl[1]==(0 if extra else 256) and physical[1]==(0 if extra else 256)
        mapping=field("MAP")
        assert (mapping[2:]==[1,1,3,1,3])==bool(extra)
        results[label]=dict(map=mapping,commit_ps=int(commits[0][-1]),drain_ps=field("DRAIN")[0],
                            ftls=ftl,physical=physical,all_256_pages_byte_equal=True)
    return dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                full_block_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),scenarios=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("server",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"comparison.json")
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        data=run(args.server.resolve(),Path(tmp))
    args.out.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data))
