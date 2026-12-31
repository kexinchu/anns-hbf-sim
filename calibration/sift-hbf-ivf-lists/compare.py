"""Match list content and candidate trajectories across three physical placements."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

from prepare import HERE, ROOT

sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import decode


def compare(root):
    layouts = {}
    reference = {}
    matched_paths = {}
    all_images = set()
    maps = set()
    total_returns = 0
    for name,path in (("aligned",root),("append",root/"append"),("matched",root/"matched")):
        result = json.loads((path/"result.json").read_text())
        verify = json.loads((path/"independent.json").read_text())
        total_returns += verify["total_page_returns"]
        image = result["image"]
        all_images.add(image["image_sha256"])
        maps.add(image["page_map_sha256"])
        base = image["list_base"]
        live = {}
        contents = {}
        for start,stop,bit in ((0,image["vector_pages"],1),(base,base+image["list_pages"],2)):
            for p in range(start,stop):
                ch,die,bank,block,page_in_block = decode(p)
                key = (ch,die,bank,block)
                live[key] = max(live.get(key,0),page_in_block+1)
                contents[key] = contents.get(key,0) | bit
        placements = Counter((contents[blk],n) for blk,n in live.items())
        groups = {}
        for threshold in (0,262):
            times = {}
            for mode in ("device","resident"):
                tag = f"{mode}-x{threshold}"
                record = json.loads((path/(tag+".json")).read_text())
                assert record["initial"]["live"] == len(live)
                for q in record["cases"]:
                    keys = q["cells"],q["ordered_candidates"],q["answer"]
                    assert reference.setdefault(q["qid"],keys) == keys
                times[mode] = sum(q["total_ps"] for q in record["cases"])/1e9
                if mode == "device":
                    lists = {}
                    with gzip.open(path/record["ledger"],"rt") as f:
                        for row in csv.DictReader(f,delimiter="\t"):
                            if row["stage"] == "list":
                                p = int(row["page"])
                                lists[(int(row["query"]),p-base)] = (row["sha256"],decode(p)[:3])
                    if name in ("append","matched"):
                        assert matched_paths.setdefault(threshold,lists) == lists
            groups[str(threshold)] = dict(resident_ms=times["resident"],device_ms=times["device"],
                                         additional_ms=times["device"]-times["resident"],ratio=times["device"]/times["resident"])
        layouts[name] = dict(list_first_page=base,thresholds=groups,
            blocks_by_domain_and_programmed_prefix_pages=[
                dict(domain={1:"vector",2:"list",3:"shared"}[domain],programmed_prefix_pages=n,blocks=count)
                for (domain,n),count in sorted(placements.items())])
    assert len(all_images) == 1 and len(maps) == 3
    return dict(layouts=layouts,identical_list_payloads_and_lanes_append_vs_matched=True,
                page_returns_verified=total_returns,ordered_shortlists_and_top10_verified=4*4*3)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=HERE)
    args=cli.parse_args()
    result=compare(args.root)
    (args.root/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
