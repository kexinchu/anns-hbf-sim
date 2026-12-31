"""Materialize sorted IVF lists alongside the original full SIFT1M FP32 corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIFT = ROOT / "build/hbf-ftl-audit/sift-1m-check"
SCRATCH = ROOT / "build/hbf-ftl-audit/sift-ivf-lists"
DATA = Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
PAGE = 4096
LIST_BASE = 131072
CODE_BYTES = 32
ID_BYTES = 8


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def prepare(sift, scratch, append, match_lanes):
    scratch.mkdir(parents=True, exist_ok=True)
    old = json.loads((sift / "metadata.json").read_text())
    assert digest(sift / "full.payload") == old["base_payload_sha256"]
    ids = np.load(sift / "by-cell.npy", mmap_mode="r")
    starts = np.load(sift / "starts.npy")
    codes = np.load(sift / "routing32.npy", mmap_mode="r")
    assert len(starts) == 1025 and (starts[0],starts[-1]) == (0,1_000_000)
    counts = np.diff(starts)
    page_counts = (counts * (CODE_BYTES + ID_BYTES) + PAGE - 1) // PAGE
    vector_pages = old["full_media_pages"]
    list_base = vector_pages if append else LIST_BASE
    if match_lanes:
        list_base += vector_pages % 64
    first = np.r_[list_base, list_base + np.cumsum(page_counts)]
    assert list_base >= vector_pages
    img = scratch / "full.payload"
    with img.open("wb") as dst:
        with (sift / "full.payload").open("rb") as src:
            shutil.copyfileobj(src, dst, 8 * 1024**2)
        for cell, count in enumerate(counts):
            nodes = ids[starts[cell]:starts[cell + 1]]
            dst.write(codes[nodes].tobytes())
            dst.write(nodes.astype("<i8").tobytes())
            dst.write(bytes(int(page_counts[cell] * PAGE - count * (CODE_BYTES + ID_BYTES))))
    with (scratch / "full.pages").open("w") as dest:
        dest.writelines(f"{p}\n" for p in range(vector_pages))
        dest.writelines(f"{p}\n" for p in range(list_base, first[-1]))
    np.save(scratch / "first_page.npy", first)
    report = dict(nlist=len(counts), nodes=len(ids), vector_pages=vector_pages, list_base=list_base,
                  code_bytes=CODE_BYTES, id_bytes=ID_BYTES, list_pages=int(sum(page_counts)),
                  list_payload_bytes=len(ids)*(CODE_BYTES+ID_BYTES), list_padding_bytes=int(sum(page_counts)*PAGE-len(ids)*40),
                  first_page_sha256=digest(scratch/"first_page.npy"), starts_sha256=digest(sift/"starts.npy"),
                  image_sha256=digest(img), page_map_sha256=digest(scratch/"full.pages"),
                  raw_base_sha256=old["data_sha256"]["sift_base.fvecs"],
                  centers_sha256=old["centers_sha256"], labels_sha256=old["labels_sha256"])
    (scratch/"image.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sift", type=Path, default=SIFT)
    cli.add_argument("--scratch", type=Path, default=SCRATCH)
    layout = cli.add_mutually_exclusive_group()
    layout.add_argument("--append", action="store_true", help="Start the list region immediately after the last vector page.")
    layout.add_argument("--match-lanes", action="store_true", help="Use separate blocks and the appended layout's channel, die and bank sequence.")
    args = cli.parse_args()
    prepare(args.sift, args.scratch, args.append, args.match_lanes)
