"""Reconstruct the phase experiment independently from timestamp, media and GPU reference ledgers."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(root, reference, base, records, tag):
    entry = records["cases"][tag]
    arm, phase = entry["arm"], entry["phase"]
    with gzip.open(reference / (arm+"-resident.json.gz"), "rt") as reader:
        plan = json.load(reader)
    groups = defaultdict(dict)
    with gzip.open(root / (tag + "-pages.tsv.gz"), "rt") as reader:
        for line in reader:
            q, group, page, start, end = map(int, line.split())
            assert q == 0 and start < end and page not in groups[group]
            original = base[2*page:2*page+2].tobytes()
            assert hashlib.sha256(original).hexdigest() == plan["payload_sha256"][str(page)]
            groups[group][page] = (start, end)
    assert len(groups) == len(plan["groups"]) == entry["rounds"]
    media = 0
    for r, pages in enumerate(plan["groups"]):
        assert set(groups[r]) == set(pages)
        starts = {s for s, e in groups[r].values()}
        assert len(starts) == 1
        media += max(e for s, e in groups[r].values()) - starts.pop()
    assert media == entry["media_ps"]
    physical = Counter()
    copy = Counter()
    programs = []
    age = arrival = start = commit = None
    active = False
    source_sense_pages = []
    with gzip.open(root / (tag + ".trace.gz"), "rt") as reader:
        for line in reader:
            row = line.split()
            if row[0] == "IMAGE-AGE" and row[1] == "0":
                age = int(row[3])
            elif row[0] == "RET-DUE":
                assert arrival is None and row[1:3] == ["0","0"]
                arrival = int(row[3])
            elif row[0] == "START":
                assert not active and arrival is not None and row[1:3] == ["0","0"]
                active = True
                start = int(row[3])
            elif row[0] == "RESERVE":
                assert row[1:4] == ["0", "0", "524288"]
            elif row[0] == "COMMIT":
                assert active and row[1:3] == ["0","1"] and copy["program-finish"] == 256
                active = False
                commit = int(row[3])
            elif row[0] == "NAND":
                _, action, tick, _, ch, die, bank, block, page = row
                physical[action] += 1
                if active and ch == die == "0":
                    copy[action] += 1
                    if action == "sense-issue":
                        assert bank == block == "0"
                        source_sense_pages.append(int(page))
                    if action == "program-finish":
                        assert (bank, block) == ("0", "32")
                        programs.append(int(page))
    assert not active and physical["sense-issue"]-copy["sense-issue"] == entry["rd"]["demand_senses"]
    assert copy["sense-issue"] == entry["rd"]["copy_senses"]
    if phase == "fresh":
        assert (age, arrival, start, commit) == (None, None, None, None)
    else:
        assert (records["lifetime_at_85C_ps"] - age - records["lead_equivalent_ps"]
                == records["initial_due_ps"][phase] == arrival <= start < commit)
        assert sorted(source_sense_pages) == programs == list(range(256))
        assert commit < arrival + records["lead_equivalent_ps"]
    assert entry["top10"] == plan["answer"]
    # The lists below characterize overlap with each query's actual
    # request--return windows, counting the union once for each serial frontier.
    overlap = 0
    for group in groups.values():
        opening = min(v[0] for v in group.values())
        closing = max(v[1] for v in group.values())
        if commit is not None:
            overlap += max(0, min(closing, commit) - max(opening, start))
    return dict(media_ps=media, query_ps=entry["end_ps"], pages=sum(map(len,groups.values())),
                original_reference_page_hashes_checked=sum(map(len,groups.values())),
                patrol_due_ps=arrival, start_ps=start, commit_ps=commit, overlap_with_page_windows_ps=overlap)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("base_npy",type=Path)
    parser.add_argument("--reference",type=Path,default=Path(__file__).resolve().parents[1]/"laion-cecc")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    base=np.load(args.base_npy,mmap_mode="r")
    assert base.shape==(1_000_000,512) and base.dtype==np.float32
    records=json.loads((args.folder/"result.json").read_text())
    checks={tag:verify(args.folder,args.reference,base,records,tag) for tag in records["cases"]}
    if args.out:
        args.out.write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks))
