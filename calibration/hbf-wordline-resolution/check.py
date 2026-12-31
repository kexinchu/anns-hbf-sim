"""Run same-block offset and data-age controls through the native HBF service."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from hbf_ftl_anns_closure import Media, PAGE
from hbf_retention_contract import wait_until

HOUR = 3_600_000_000_000_000
LIFE = 5 * HOUR
OFFSETS = (tuple(range(6)), tuple(range(8, 14)))
SOURCE = tuple(i * 64 for i in range(16))


def payload(page):
    return hashlib.shake_256(str(page).encode()).digest(PAGE)


def read_counts(media):
    media.send("READ-RECOVERY")
    tag,*fields=media.receive()
    assert tag=="READ-RECOVERY"
    return list(map(int,fields))


def run(binary,work,offsets,start_age,threshold):
    image=work/"pages"
    content=work/"payload"
    image.write_text("".join(f"{p}\n" for p in SOURCE))
    content.write_bytes(b"".join(payload(p) for p in SOURCE))
    trace=work/"events"
    lifetime=None if threshold else (LIFE,40_000,1040)
    with Media(binary,image,content,threshold,retention=lifetime,pool=2,trace=trace) as media:
        maps=[media.mapping(p) for p in SOURCE]
        assert all(m[:5]==maps[0][:5] and m[5]==i for i,m in enumerate(maps))
        if start_age: wait_until(media,start_age)
        times=[]
        for i in offsets:
            p=SOURCE[i]
            before=media.now
            assert media.fetch_pages([p],0,PAGE)[p]==payload(p)
            times.append(media.now-before)
        media.command("DRAIN")
        immediate=media.counts()
        errors=read_counts(media)
        if lifetime:
            assert media.retention_counts()["notices"]==0
            wait_until(media,LIFE-1)
            assert media.retention_counts()["notices"]==0
            wait_until(media,LIFE)
            assert media.retention_counts()["notices"]==1
            media.command("DRAIN")
        ftl=media.counts()
        source_generation=media.page_generation(SOURCE[0])
    lines=[line.split() for line in trace.read_text().splitlines()]
    physical_offsets=[int(r[-1]) for r in lines if r[:2]==["NAND","sense-issue"]][:len(offsets)]
    assert physical_offsets==list(offsets),physical_offsets
    starts=[int(r[-1]) for r in lines if r[0]=="START"]
    notices=[int(r[-1]) for r in lines if r[0]=="RET-DUE"]
    assert len(starts)==1 and notices==([LIFE] if lifetime else [])
    assert ftl["refreshes"]==1 and ftl["programs"]==16 and source_generation==1
    return dict(start_age_ps=start_age,threshold=threshold,demand_physical_page_offsets=physical_offsets,
                demand_latency_ps=times,post_read_counts=immediate,read_error_counters=errors,
                migration_start_ps=starts[0],retention_notice_ps=notices,final_ftl=ftl,
                verified_full_payloads=len(times),block_address_generation_ch_die_bank_block=maps[0][:5])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/rolling_page_server-read-fault-pin")
    p.add_argument("--out",type=Path,default=HERE/"result.json")
    args=p.parse_args()
    cases=[]
    with tempfile.TemporaryDirectory() as tmp:
        for threshold,ages in ((0,(0,3*HOUR)),(6,(0,))):
            for age in ages:
                pair=[run(args.server.resolve(),Path(tmp),offsets,age,threshold) for offsets in OFFSETS]
                assert all(a==pair[1][k] for k,a in pair[0].items() if k!="demand_physical_page_offsets")
                cases.extend(pair)
    assert cases[0]["demand_latency_ps"]==cases[2]["demand_latency_ps"]
    assert all(c["read_error_counters"]==[0]*len(c["read_error_counters"]) for c in cases)
    report=dict(server_sha256=hashlib.sha256(args.server.read_bytes()).hexdigest(),
                scope="Physical page offsets in the simulated block. No mapping to NAND wordlines, strings, bits/cell or vendor error rates is assumed.",
                pages_per_programmed_prefix=len(SOURCE),retention_cases_reference_C=40,reference_age_ps=LIFE,
                verified_full_payloads=sum(c["verified_full_payloads"] for c in cases),cases=cases)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(cases[0]))


if __name__=="__main__":main()
