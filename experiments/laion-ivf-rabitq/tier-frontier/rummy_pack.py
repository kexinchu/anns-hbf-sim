"""Pack the existing LAION IVF lists into 4-KiB-aligned sequences of raw vectors."""

import argparse
import json
from pathlib import Path
import numpy as np
from graph_hbf_ab import ivf_file_arrays

WORK = Path("build/laion-ivf/scale/data")
OUT = Path("build/tier-frontier/rummy")


def prepare(n):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{n}m.packed.f16"
    if (OUT / f"{n}m.index.npz").exists() and target.exists():
        return
    shard_ids = json.loads((WORK / "30m.shards.json").read_text())[:n]
    sizes, labels = [], []
    with target.with_suffix(".partial").open("wb") as out:
        for j, shard in enumerate(shard_ids):
            source = (
                WORK / f"{shard:03}.index"
                if shard
                else Path("build/laion-ivf/data/ivf1024-rabitq7.bin")
            )
            lengths, ids, rotation, *_ = ivf_file_arrays(source)
            raw = np.load(WORK / f"{shard:03}.npy", mmap_mode="r")
            at = 0
            for length in lengths.astype(int):
                local = ids[at : at + length]
                vectors = raw[local]
                vectors.tofile(out)
                pad = (-length) % 4
                out.write(bytes(pad * 1024))
                labels.append(
                    np.pad(
                        local.astype("i4") + j * 1_000_000, (0, pad), constant_values=-1
                    )
                )
                at += length
            sizes.extend(lengths)
            print(f"packed {j + 1}/{n} shards", flush=True)
        out.flush()
    target.with_suffix(".partial").replace(target)
    np.savez(
        OUT / f"{n}m.index.npz",
        sizes=np.asarray(sizes, "i4"),
        rotation=rotation,
        labels=np.concatenate(labels),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", type=int, nargs="+")
    for size in parser.parse_args().sizes:
        prepare(size)
