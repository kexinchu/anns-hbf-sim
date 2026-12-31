"""Additional front-first controls with paired GPU calibration and explicit stress costs."""
import sys,json
from pathlib import Path
import admit,replay,calibrate
from replay import E,sha,frozen

def main():
    out=Path(sys.argv[1])
    deps=[frozen(E/'results/score-003',f) for f in ('scores.csv','checks.csv','stats.json')]
    deps.extend([E/'configs'/f for f in ('calibration.md','admission.md','front-extra.md')])
    (out/'fit-inputs.json').write_text(json.dumps({str(f):sha(f) for f in deps},indent=2))
    def case(out,big,exe,spec):
        replay.write_fees=calibrate.fitted if spec.startswith('fit') else calibrate.base_price
        replay.case(out,big,exe,spec)
    admit.case=case
    admit.main()
if __name__=='__main__':main()
