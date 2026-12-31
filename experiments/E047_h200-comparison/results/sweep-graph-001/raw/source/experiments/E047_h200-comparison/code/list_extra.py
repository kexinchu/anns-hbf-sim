"""Supplemental B2 and full-query-width replay, kept independent of first sweep."""
import sys
from pathlib import Path
import list_layout as L
import list_common as C
import list_rummy as R
def run():
    out=Path(sys.argv[1]);R.RBS=L.RBS=[2,1024]
    if len(sys.argv)<3:
        d=out/'layout';d.mkdir();L.layout(d,'rummy')
    else:
        C.LAYOUT=Path(sys.argv[2]);R.out=out;R.begin=C.ns();(out/'traces').mkdir()
        R.initialize();tasks,items,res=R.prepare()
        R.scans(tasks,items,res);R.finish(items,res)
if __name__=='__main__':run()
