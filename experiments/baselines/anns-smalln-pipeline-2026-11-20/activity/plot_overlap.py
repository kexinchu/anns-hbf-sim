"""Standalone plots from actual CUPTI records, executed on the remote host."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from analyze_overlap import analyze, category

parser = argparse.ArgumentParser()
parser.add_argument('traces', type=Path, nargs='+')
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--zoom-ms', type=float, default=0)
args = parser.parse_args()
colors = dict(kernel='#2867a5', h2d='#d99022', d2h='#279f79', d2d='#895ba6', other_copy='#777777')
fig, axes = plt.subplots(len(args.traces), 1, figsize=(12, 2.7 * len(args.traces)), squeeze=False)
common_span = args.zoom_ms or max(analyze(p)['span_ms'] for p in args.traces)
for ax, path in zip(axes[:, 0], args.traces):
    result = analyze(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = [r for r in rows if r['type'] in ('kernel', 'memcpy')]
    start = result['markers'].get('endpoint_start', min(r['start_ns'] for r in records))
    lanes = sorted({(r['device'], r['context'], r['stream']) for r in records})
    for n, lane in enumerate(lanes):
        for kind, color in colors.items():
            intervals = [((r['start_ns'] - start) / 1e6, (r['end_ns'] - r['start_ns']) / 1e6)
                         for r in records if (r['device'], r['context'], r['stream']) == lane and category(r) == kind]
            if intervals:
                ax.broken_barh(intervals, (n - .32, .64), facecolors=color, linewidth=0)
    ax.set_yticks(range(len(lanes)), [f'stream {s}' for _, _, s in lanes])
    ax.set_xlim(0, common_span)
    ax.set_xlabel('Time from endpoint start (ms)')
    label = path.parent.name if path.stem == 'activity' else path.stem
    ax.set_title(label + ' — instrumented activities', loc='left', fontsize=10)
    ax.grid(axis='x', alpha=.2)
fig.legend(handles=[Patch(facecolor=c, label=k) for k, c in colors.items() if k in ('kernel', 'h2d', 'd2h')],
           loc='upper center', ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .95))
args.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out.with_suffix('.png'), dpi=180)
fig.savefig(args.out.with_suffix('.pdf'))
print(str(args.out.with_suffix('.png')))
