"""Read-only T133 handoff. Run in verification/ once all primary data are available."""
import json
from pathlib import Path
from crosscheck import SIZES,check
from replay import one,compare

BASE=Path(__file__).resolve().parent

def audit():
    ids=[suite+'-001' for suite in SIZES]
    runs={k:one(k) for k in ids}
    assert all(len(v['cases'])==SIZES[v['suite']] for v in runs.values())
    report=dict(checks=compare(runs),runs=runs)
    print(json.dumps(report,indent=2))

if __name__=='__main__':audit()
