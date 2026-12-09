import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1]);rows=list(csv.DictReader(p.open()));r=rows[-1]
out={k:v for k,v in r.items() if ('average_warps_issue_stalled_' in k or ('pipe_' in k and '.avg.pct' in k) or 'op_ffma' in k or 'clock' in k and ('sm__' in k or 'smsp__' in k))}
print(json.dumps(out,indent=2));p.with_suffix('.selected.json').write_text(json.dumps(out,indent=2))
