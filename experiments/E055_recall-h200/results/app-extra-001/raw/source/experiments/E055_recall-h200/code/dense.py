import cagra_trace as g
from pathlib import Path
import sys,json
assert json.loads((g.source.parent/'run.json').read_text())['status']=='completed'
stops=(9,11,14,18,22,26,28,30,34,36,38,40,42,44,46,56,80,112)
assert not set(stops).intersection(g.stops)
g.stops=stops
g.assemble(Path(sys.argv[1]))
