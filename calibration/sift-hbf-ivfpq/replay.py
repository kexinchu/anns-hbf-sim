"""Drive true residual ADC from HBF list pages and rerank from returned FP32 pages."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import faiss
import numpy as np

from prepare import DATA, FIRST, HERE, M, PAGE, ROOT, SCRATCH, digest, vecs

sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import AddressMedia, decode, trace_counts

TIMING=(2,2,2_720_000,20_000_000,100_000_000,1)


def adc(query,centroid,codebook,codes):
    residual=(query-centroid).reshape(M,1,8)
    table=np.sum((residual-codebook)**2,axis=2,dtype=np.float32)
    components=table[np.arange(M),codes]
    return np.add.accumulate(components,axis=1)[:,-1]


def replay(task):
    layout,x,args=task
    faiss.omp_set_num_threads(1)
    name=f"{layout}-x{x}"
    start=FIRST[layout]
    manifest=json.loads((args.scratch/"image.json").read_text())
    sizes=np.load(args.scratch/"sizes.npy")
    first=start+np.load(args.scratch/"page offsets.npy")
    centers=np.load(args.scratch/"coarse.npy")
    pq=np.load(args.scratch/"pq.npy")
    queries=vecs(args.data/"sift_query.fvecs",128,"<f4")
    official=vecs(args.data/"sift_groundtruth.ivecs",100,"<i4")
    ref=faiss.read_index(str(args.scratch/"sift-IVF1024-PQ16x8.faiss"))
    ref.use_precomputed_table=-1
    assert ref.nprobe==8 and ref.by_residual and ref.code_size==16
    vector_blocks={decode(p)[:-1] for p in range(manifest["vector_pages"])}
    list_blocks={decode(p)[:-1] for p in range(start,start+manifest["list_pages"])}
    image=np.memmap(args.scratch/"full.payload",dtype="u1",mode="r").reshape(-1,PAGE)
    ledger=args.out/(name+"-pages.tsv.gz")
    migration_log=args.out/(name+"-commits.tsv.gz")
    records=[]
    with gzip.open(ledger,"wt") as sink,TemporaryDirectory() as tmp:
        trace=Path(tmp)/"events"
        sink.write("query\tstage\tpage\toffered_ps\tgroup_done_ps\tsha256\n")
        with AddressMedia(args.server,(args.scratch/(layout+".pages"),args.scratch/"full.payload"),
                          TIMING,x,x>0,trace) as media:
            initial=media.inventory()
            for qid in range(4):
                q=np.array(queries[qid])
                begin=media.now
                def fetch(pages,stage):
                    tick=media.now
                    returned=media.fetch_pages(pages,0,PAGE)
                    for p,val in returned.items():
                        location=p if p<start else manifest["vector_pages"]+p-start
                        assert val==image[location].tobytes()
                        sink.write(f"{qid}\t{stage}\t{p}\t{tick}\t{media.now}\t{hashlib.sha256(val).hexdigest()}\n")
                    return returned
                coarse=((centers-q)**2).sum(axis=1)
                cells=np.lexsort((np.arange(len(centers)),coarse))[:8]
                assert np.array_equal(cells,ref.quantizer.search(q[None,:],8)[1][0])
                list_pages=[p for c in cells for p in range(first[c],first[c+1])]
                returned=fetch(list_pages,"list")
                ids=[]
                approx=[]
                for c in cells:
                    count=int(sizes[c])
                    stream=b"".join(returned[p] for p in range(first[c],first[c+1]))
                    codes=np.frombuffer(stream,"u1",count*M).reshape(count,M)
                    row_ids=np.frombuffer(stream,"<i8",count,offset=count*M)
                    assert stream[count*(M+8):]==bytes(len(stream)-count*(M+8))
                    ids.append(row_ids)
                    approx.append(adc(q,centers[c],pq,codes))
                ids=np.concatenate(ids)
                approx=np.concatenate(approx)
                ordered=np.lexsort((ids,approx))[:256]
                frontier=ids[ordered]
                middle=media.now
                # Compare the entire score population by IDs, not only winners.
                native_d,native_i=ref.search(q[None,:],len(ids))
                native_i,native_d=native_i[0],native_d[0]
                i_sort=np.argsort(ids);ref_sort=np.argsort(native_i)
                assert np.array_equal(ids[i_sort],native_i[ref_sort])
                errors=np.abs(approx[i_sort]-native_d[ref_sort])
                # Faiss's SIMD summation order can differ by several FP32 ulps.
                np.testing.assert_allclose(approx[i_sort],native_d[ref_sort],rtol=8e-7,atol=1e-3)
                native_256=ref.search(q[None,:],256)[1][0]
                assert np.array_equal(frontier,native_256) and np.array_equal(frontier,native_i[:256])
                pages=np.unique(frontier//8).tolist()
                returned=fetch(pages,"vector")
                candidates=np.stack([np.frombuffer(returned[int(i)//8],"<f4",128,offset=512*int(i%8))
                                     for i in frontier]).astype(np.int32)
                exact=np.sum((candidates-q.astype(np.int32))**2,axis=1,dtype=np.int64)
                answer=frontier[np.lexsort((frontier,exact))[:10]]
                records.append(dict(qid=qid,begin_ps=begin,end_ps=media.now,total_ps=media.now-begin,
                    list_ps=middle-begin,rerank_ps=media.now-middle,cells=cells.tolist(),rows=len(ids),
                    list_pages=len(list_pages),vector_pages=len(pages),ordered_frontier=frontier.tolist(),
                    reranked_top10=answer.tolist(),native_raw_pq_top10=native_i[:10].tolist(),
                    raw_pq_hits=int(np.isin(native_i[:10],official[qid,:10]).sum()),
                    exact_rerank_hits=int(np.isin(answer,official[qid,:10]).sum()),
                    max_adc_error=float(errors.max()),max_relative_adc_error=float(np.max(errors/native_d[ref_sort])),
                    native_adc_256_to_257_gap=float(native_d[256]-native_d[255])))
            media.command("DRAIN")
            counters=media.counts();physical=media.physical_counts();final=media.inventory()
        recount,pressure=trace_counts(trace,x)
        assert physical==recount and not counters["inflight"] and not final["reserved"]
        assert counters["refreshes"]==pressure["migration_commits"] and not physical["senses_above_x"]
        commits=Counter()
        with trace.open("rb") as log,gzip.open(migration_log,"wt") as saved:
            saved.write("logical_block_page\tgeneration\tfinish_ps\tdomain\n")
            for line in log:
                if line.startswith(b"COMMIT "):
                    _,page,generation,tick=line.split()
                    block=decode(int(page))[:-1]
                    assert block in list_blocks|vector_blocks
                    domain="shared" if block in list_blocks&vector_blocks else ("list" if block in list_blocks else "vector")
                    commits[domain]+=1
                    saved.write(f"{int(page)}\t{int(generation)}\t{int(tick)}\t{domain}\n")
        assert sum(commits.values())==counters["refreshes"]
    record=dict(layout=layout,threshold=x,server_sha256=digest(args.server),initial=initial,final=final,
                physical=physical,maintenance=counters,commits=dict(commits),cases=records,
                ledger=ledger.name,ledger_sha256=digest(ledger),migration_log=migration_log.name,
                migration_log_sha256=digest(migration_log),list_base=start,
                initial_shared_blocks=len(vector_blocks&list_blocks),payload_sha256=manifest["medium_payload_sha256"],
                address_map_sha256=manifest["map_sha256"][layout],native_index_sha256=manifest["native_index_sha256"])
    (args.out/(name+".json")).write_text(json.dumps(record,indent=2)+"\n")
    print(name,[round(q["total_ps"]/1e9,6) for q in records],dict(commits),flush=True)
    return record


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--scratch",type=Path,default=SCRATCH)
    cli.add_argument("--out",type=Path,default=HERE)
    cli.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/rolling_page_server-read-fault-pin")
    cli.add_argument("--jobs",type=int,default=4)
    args=cli.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.scratch/"image.json").read_text())
    assert digest(args.scratch/"full.payload")==manifest["medium_payload_sha256"]
    assert digest(args.scratch/"sift-IVF1024-PQ16x8.faiss")==manifest["native_index_sha256"]
    for f,h in manifest["files"].items():assert digest(args.scratch/f)==h
    for layout,h in manifest["map_sha256"].items():assert digest(args.scratch/(layout+".pages"))==h
    plans=[(l,x,args) for x in (262,0) for l in FIRST]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:all_results=list(pool.map(replay,plans))
    summary={}
    for r in all_results:
        records=r["cases"]
        summary[f'{r["layout"]}-x{r["threshold"]}']=dict(
            query_ms=[q["total_ps"]/1e9 for q in records],list_ms=[q["list_ps"]/1e9 for q in records],
            list_pages=sum(q["list_pages"] for q in records),vector_pages=sum(q["vector_pages"] for q in records),
            raw_pq_hits=[q["raw_pq_hits"] for q in records],reranked_hits=[q["exact_rerank_hits"] for q in records],
            committed_blocks=r["commits"],adc_values_compared=sum(q["rows"] for q in records))
    (args.out/"result.json").write_text(json.dumps(dict(image=manifest,cases=summary),indent=2)+"\n")
