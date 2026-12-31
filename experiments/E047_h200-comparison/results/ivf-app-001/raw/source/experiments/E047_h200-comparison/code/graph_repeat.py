"""Repeat only B>=128 for a median application time and boundary checks."""
from pathlib import Path
import sys
import graph_native as native
if __name__=='__main__':
    raw,build,order=sys.argv[1:]
    native.BATCHES = ((1024, 512, 256, 128) if order=='descending' else (128, 256, 512, 1024))
    native.calibrate(Path(raw),Path(build))
