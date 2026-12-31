"""Run the identical SIFT1M IVF search on resident or HBF-returned inverted lists."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from prepare import CODE_BYTES, DATA, HERE, ID_BYTES, PAGE, ROOT, SCRATCH, SIFT, digest

REF = HERE.parent / "sift-hbf"
source = importlib.util.spec_from_file_location("sift_reference", REF / "replay.py")
sift = importlib.util.module_from_spec(source)
source.loader.exec_module(sift)
from hbf_ftl_address_layout import decode


def replay(task):
    mode, x, args = task
    tag = f"{mode}-x{x}"
    prior = json.loads((REF / f"ivf-x{x}.json").read_text())
    assert digest(args.server) == prior["server_sha256"]
    image = json.loads((args.scratch/"image.json").read_text())
    list_base = image["list_base"]
    vector_blocks = {decode(p)[:-1] for p in range(image["vector_pages"])}
    list_blocks = {decode(p)[:-1] for p in range(list_base,list_base+image["list_pages"])}
    first = np.load(args.scratch / "first_page.npy")
    starts = np.load(args.sift / "starts.npy")
    lengths = np.diff(starts)
    assert digest(args.scratch/"first_page.npy") == image["first_page_sha256"]
    assert digest(args.sift/"starts.npy") == image["starts_sha256"]
    centers = np.load(args.sift / "centers.npy", mmap_mode="r")
    assert hashlib.sha256(centers.tobytes()).hexdigest() == image["centers_sha256"]
    queries = sift.vec_file(args.data/"sift_query.fvecs", 128, "<f4")
    full = np.memmap(args.scratch/"full.payload", dtype="u1", mode="r").reshape(-1, PAGE)
    resident_lists = None
    if mode == "resident":
        resident_lists = memoryview(full[image["vector_pages"]:].tobytes())
    page_log = args.out/(tag+"-pages.tsv.gz")
    cases = []
    commits = Counter()
    with tempfile.TemporaryDirectory() as tmp, gzip.open(page_log, "wt") as ledger:
        trace = Path(tmp)/"physical-events"
        ledger.write("query\tstage\tpage\toffered_ps\tgroup_done_ps\tsha256\n")
        with sift.AddressMedia(args.server, (args.scratch/"full.pages", args.scratch/"full.payload"),
                               sift.TIMING, x, x > 0, trace) as media:
            initial = media.inventory()
            for qid in sift.QIDS:
                q = queries[qid]
                reference = prior["results"][qid]
                begin = media.now
                def read(pages, stage):
                    offered = media.now
                    returned = media.fetch_pages(pages, 0, PAGE)
                    for page, value in returned.items():
                        expected = page if page < list_base else image["vector_pages"] + page - list_base
                        assert value == full[expected].tobytes()
                        ledger.write(f"{qid}\t{stage}\t{page}\t{offered}\t{media.now}\t{hashlib.sha256(value).hexdigest()}\n")
                    return returned
                coarse = ((centers-q)**2).sum(axis=1)
                cells = np.lexsort((np.arange(len(centers)),coarse))[:8]
                assert cells.tolist() == reference["cells"]
                pages = [p for c in cells for p in range(first[c],first[c+1])]
                list_ids, list_codes = [], []
                if mode == "resident":
                    contents = [resident_lists[(first[c]-list_base)*PAGE:(first[c+1]-list_base)*PAGE]
                                for c in cells]
                    list_reads = 0
                else:
                    returned = read(pages,"list")
                    contents = [b"".join(returned[p] for p in range(first[c],first[c+1])) for c in cells]
                    list_reads = len(pages)
                for c,payload in zip(cells,contents,strict=True):
                    n = int(lengths[c])
                    list_codes.append(np.frombuffer(payload,"u1",n*CODE_BYTES).reshape(n,CODE_BYTES))
                    list_ids.append(np.frombuffer(payload,"<i8",n,offset=n*CODE_BYTES))
                    assert payload[n*(ID_BYTES+CODE_BYTES):] == bytes(len(payload)-n*(ID_BYTES+CODE_BYTES))
                middle = media.now
                entries = np.concatenate(list_ids)
                approx = sift.score(np.concatenate(list_codes),q[::4])
                finalists = entries[np.lexsort((entries,approx))[:256]]
                assert sift.ids_digest(finalists) == reference["frontier_digests"][0]
                assert len(entries) == reference["list_entries"]
                vectors = read(np.unique(finalists//8).tolist(),"vector")
                coordinates = np.stack([np.frombuffer(vectors[int(i)//8], "<f4",128,
                                                      offset=(int(i)%8)*512) for i in finalists])
                exact = sift.score(coordinates,q)
                answer = finalists[np.lexsort((finalists,exact))[:10]].tolist()
                assert answer == reference["answer"]
                cases.append(dict(qid=qid,begin_ps=begin,end_ps=media.now,total_ps=media.now-begin,
                             list_ps=middle-begin,vector_ps=media.now-middle,cells=cells.tolist(),
                             list_entries=len(entries),list_pages=list_reads,vector_pages=len(vectors),
                             ordered_candidates=finalists.tolist(),answer=answer,official_hits=reference["hits"]))
            media.command("DRAIN")
            physical, maintenance, final = media.physical_counts(), media.counts(), media.inventory()
            assert final["reserved"] == 0 and maintenance["inflight"] == 0
        counts, pressure = sift.trace_counts(trace,x)
        assert counts == physical and pressure["migration_commits"] == maintenance["refreshes"]
        assert not physical["senses_above_x"]
        if x: assert physical["peak_per_erase_epoch"] <= x
        with trace.open("rb") as raw:
            for line in raw:
                if line.startswith(b"COMMIT "):
                    block = decode(int(line.split()[1]))[:-1]
                    assert block in vector_blocks or block in list_blocks
                    domain = "shared" if block in vector_blocks and block in list_blocks else (
                             "vector" if block in vector_blocks else "list")
                    commits[domain] += 1
        assert sum(commits.values()) == maintenance["refreshes"]
    result = dict(mode=mode,threshold=x,image_sha256=image["image_sha256"],page_map_sha256=image["page_map_sha256"],
                  server_sha256=prior["server_sha256"],
                  timing_ps=list(sift.TIMING),initial=initial,drained=final,physical=physical,maintenance=maintenance,
                  committed_list_blocks=commits["list"],committed_vector_blocks=commits["vector"],
                  committed_shared_blocks=commits["shared"],initial_list_only_blocks=len(list_blocks-vector_blocks),
                  initial_shared_blocks=len(list_blocks&vector_blocks),cases=cases,
                  ledger=page_log.name,ledger_sha256=digest(page_log))
    (args.out/(tag+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(tag,[round(q["total_ps"]/1e9,6) for q in cases],dict(commits),flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sift",type=Path,default=SIFT)
    cli.add_argument("--scratch",type=Path,default=SCRATCH)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/rolling_page_server-read-fault-pin")
    cli.add_argument("--out",type=Path,default=HERE)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    image = json.loads((args.scratch/"image.json").read_text())
    assert image["image_sha256"] == digest(args.scratch/"full.payload")
    assert image["page_map_sha256"] == digest(args.scratch/"full.pages")
    tasks = [(m,x,args) for x in (262,0) for m in ("device","resident")]
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        all_results = list(workers.map(replay,tasks))
    cases = {}
    for result in all_results:
        q = result["cases"]
        cases[f'{result["mode"]}-x{result["threshold"]}'] = dict(
            query_ms=[c["total_ps"]/1e9 for c in q],list_ms=[c["list_ps"]/1e9 for c in q],
            vector_ms=[c["vector_ps"]/1e9 for c in q],list_pages=[c["list_pages"] for c in q],
            vector_pages=[c["vector_pages"] for c in q],list_entries=[c["list_entries"] for c in q],
            official_hits=[c["official_hits"] for c in q],list_commits=result["committed_list_blocks"],
            vector_commits=result["committed_vector_blocks"],shared_commits=result["committed_shared_blocks"])
    (args.out/"result.json").write_text(json.dumps(dict(image=image,cases=cases),indent=2)+"\n")
