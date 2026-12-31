"""Two reverse-ordered sweeps for use after the expensive index builds finish."""
import os
from pathlib import Path
import subprocess

run=Path(__file__).with_name('run.sh')
# Alternate code widths per setting. Reversing the schedule also reverses
# which width runs first in each pair. run.sh locks each GPU point separately.
depths=[76,32,84,12,80,48,96,72,192,74,88,75,68,77,78]
sequence=[(width,L) for n,L in enumerate(depths)
          for width in ((128,224) if n%2==0 else (224,128))]
for rep,pairs in ((3,sequence),(4,sequence[::-1])):
    for width,L in pairs:
        env={**os.environ,'PQ_BYTES':str(width),'REP':str(rep)}
        subprocess.run(['bash',run,str(L)],env=env,check=True)
        print(width,L,rep,flush=True)
