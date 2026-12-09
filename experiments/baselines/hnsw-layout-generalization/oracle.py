"""Construct a shared layout by greedily eliminating demand-sense frontiers.

For an expansion to be sense-free, every demanded page must contain an earlier
requested vector. Merge whole groups subject to page capacity, rolling back all
merges if the expansion cannot be covered. Committed coverage remains valid under
later merges. This is a feasible offline witness, not a proof of global optimality.
Actual finite bank-buffer residency is checked by replay, not assumed here.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np


def fit_frontier_layout(traces, n_vectors, per_page=8):
    parent = np.arange(n_vectors, dtype=np.int32)
    groups = {}
    position = []
    previous = []
    candidates = []
    for qi, query in enumerate(traces):
        where = {int(v): wi for wi, wave in enumerate(query) for v in wave}
        position.append(where)
        earlier = []
        prefixes = []
        for wi, wave in enumerate(query):
            prefixes.append(len(earlier))
            if wave and earlier:
                candidates.append((len(wave), -wi, qi, wi))
            earlier.extend(map(int, wave))
        previous.append((earlier, prefixes))
    def root(v):
        while parent[v] != v:
            v = int(parent[v])
        return v
    def members(r):
        return groups.get(r, [r])
    committed = 0
    for _, _, qi, wi in sorted(candidates):
        where = position[qi]
        demands = traces[qi][wi]
        earlier, prefixes = previous[qi]
        donors = earlier[:prefixes[wi]]
        changes = []
        success = True
        for vector in demands:
            target = root(int(vector))
            target_members = members(target)
            if any(where.get(v, 10**9) < wi for v in target_members):
                continue
            needed = len(target_members)
            # Dense donor pages use spare space efficiently. Tie order is fixed
            # by the query's revealed history, never by the evaluated test scores.
            best = None
            best_size = -1
            checked = set()
            for donor in donors:
                source = root(donor)
                if source in checked or source == target:
                    continue
                checked.add(source)
                size = len(members(source))
                if size + needed <= per_page and size > best_size:
                    best, best_size = source, size
                    if size + needed == per_page:
                        break
            if best is None:
                success = False
                break
            changes.append((best, target, groups.get(best)))
            parent[target] = best
            groups[best] = members(best) + target_members
        if success:
            committed += 1
        else:
            for source, target, old in reversed(changes):
                parent[target] = target
                if old is None:
                    groups.pop(source, None)
                else:
                    groups[source] = old
    # Group-preserving first-fit decreasing fill uses at most one original copy.
    # Pad groups with free singleton vectors wherever possible. Shared unused
    # corpus records provide filler without information about unseen queries.
    roots = [i for i in range(n_vectors) if parent[i] == i]
    occupied = [members(r) for r in roots if len(members(r)) > 1]
    singles = [r for r in roots if len(members(r)) == 1]
    pages = []
    singleton_offset = 0
    for group in sorted(occupied, key=lambda g: (-len(g), min(g))):
        need = per_page - len(group)
        fill = singles[singleton_offset:singleton_offset + need]
        singleton_offset += len(fill)
        pages.append(group + fill)
    rest = singles[singleton_offset:]
    pages.extend(rest[i:i+per_page] for i in range(0,len(rest),per_page))
    mapping = np.full(n_vectors, -1, dtype=np.int32)
    for page, group in enumerate(pages):
        mapping[group] = page
    assert (mapping >= 0).all()
    assert np.bincount(mapping).max() <= per_page
    metadata = dict(committed_frontiers=committed, considered_frontiers=len(candidates),
                    pages=len(pages), packed_page_floor=(n_vectors+per_page-1)//per_page)
    return mapping, metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace')
    parser.add_argument('output')
    parser.add_argument('--n', type=int, default=1_000_000)
    parser.add_argument('--per-page', type=int, default=8)
    args = parser.parse_args()
    traces = json.loads(Path(args.trace).read_text())
    layout, metadata = fit_frontier_layout(traces,args.n,args.per_page)
    np.save(args.output,layout)
    print(json.dumps(metadata),flush=True)
