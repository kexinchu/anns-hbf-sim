"""No segmentation, used to isolate what can be gained by pooling whole batches."""
from pathlib import Path
import sys
import slabs
slabs.CFG=dict(slabs.CFG,chunks_mib=[4096])
slabs.generate(Path(sys.argv[1]),1)
