"""Verify published input files, optionally fetching missing bytes. Never run donor code."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PINNED = HERE.parents[2] / "docs/research/hbf-external-calibration-20261223/external.json"
PUBLIC = HERE / "public"
FILES = ("manifest.json", "external_summary.csv", "media_saturation.csv")


def verify(fetch=False):
    pin = json.loads(PINNED.read_text())
    for name in FILES:
        path = PUBLIC / name
        if not path.exists() and fetch:
            with urlopen(pin["source"]+name, timeout=30) as remote:
                raw = remote.read()
        else:
            raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if name == 'manifest.json':
            assert digest == pin["manifest_sha256"]
            manifest = json.loads(raw)
        else:
            assert digest == pin["files"][name]["sha256"] == manifest[name]["sha256"]
            assert len(list(csv.DictReader(raw.decode().splitlines()))) == pin["files"][name]["rows"]
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        print(digest, name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fetch", action="store_true")
    verify(cli.parse_args().fetch)
