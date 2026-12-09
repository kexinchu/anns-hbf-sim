"""Remove demand served by permanently HBM-resident upper-layer vectors.

Empty expansions stay in place. Original traces still describe distance-compute
and frontier decisions; these filtered traces describe only HBF demand.
"""
from pathlib import Path
import json
import numpy as np


def filter_resident(traces, resident):
    return [[[int(v) for v in wave if not resident[v]] for wave in query] for query in traces]


if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    resident=np.load(root/'data/upper_node_mask.npy')
    stats={'resident_vectors':int(resident.sum()),'vector_bytes':512,'resident_payload_bytes':int(resident.sum())*512}
    for split in ('train','validation','test'):
        traces=json.loads((root/f'{split}_trace.json').read_text())
        filtered=filter_resident(traces,resident)
        (root/f'{split}_io_trace.json').write_text(json.dumps(filtered))
        before=sum(len(w) for q in traces for w in q)
        after=sum(len(w) for q in filtered for w in q)
        stats[split]={'queries':len(traces),'vector_reads_before':before,'vector_reads_after':after,
                      'removed_fraction':1-after/before,'nonempty_waves_before':sum(bool(w) for q in traces for w in q),
                      'nonempty_waves_after':sum(bool(w) for q in filtered for w in q)}
    (root/'resident_trace_metadata.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
