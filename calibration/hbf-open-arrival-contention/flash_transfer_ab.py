"""Separate FlashLab's stack TSV and per-plane lanes using the paired ANNS payload streams."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from replay import digest, flashlab, prepare

VARIANTS = {
    "original": {},
    "stack_tsv_64": {"hbf-tsv-bw": 64},
    "stack_tsv_128": {"hbf-tsv-bw": 128},
    "plane_lane_16": {"hbf-media-lane-bw": 16},
    "stack_64_plane_16": {"hbf-tsv-bw": 64, "hbf-media-lane-bw": 16},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flashlab", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.flashlab.resolve()
    sys.path.insert(0,str(root))
    here = Path(__file__).resolve().parent
    baseline = json.loads(args.baseline.read_text())
    assert digest(root / "build/hbfsim") == baseline["flashlab_binary_sha256"]
    cfg_text = (root / "configs/systems/4hbm-4hbf.cfg").read_text()
    assert "hbf-tsv-bw=1644" in cfg_text and "hbf-media-lane-bw=2048" in cfg_text
    data = dict(baseline_sha256=digest(args.baseline), flashlab_binary_sha256=baseline["flashlab_binary_sha256"],
                default_bytes_per_ns={"shared_stack_tsv":1644,"each_plane_lane":2048}, variants=VARIANTS,
                note="64 GB/s is the same aggregate numerical budget as four EventLab 16 GB/s links; one shared TSV vs four die-routed links and wire overheads remain different.", traces={})
    with tempfile.TemporaryDirectory() as temp:
        for arm in ("ivf","graph-exact"):
            src = here.parent/"laion-hbf-page-cross-model"/arm/"page-pairs.csv.gz"
            assert digest(src) == baseline["traces"][arm]["fixture_sha256"]
            original, _ = prepare(src)
            refs={r["interval_ns"]:r for r in baseline["traces"][arm]["points"]}
            rows=[]
            for interval in (4096,64,0):
                arrivals=np.arange(len(original), dtype="int64")*interval
                variants={}
                for name,params in VARIANTS.items():
                    _, variants[name] = flashlab(Path(temp),original,arrivals,f"{arm}_{interval}_{name}",params)
                assert abs(variants["original"]["page_response_ns"]["p99"]-
                           refs[interval]["flashlab"]["page_response_ns"]["p99"]) < 1e-6
                rows.append(dict(interval_ns=interval, measurements=variants))
            data["traces"][arm]=rows
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
