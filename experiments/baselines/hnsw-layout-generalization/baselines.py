"""Run author Gorder, Porder, RCM and a conventional BFS layout on a frozen HNSW graph."""
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def profile_weights(graph, trace, parents):
    weights = np.ones(graph.shape, dtype=np.float32)
    for query, sources in zip(trace, parents, strict=True):
        for wave, source in zip(query, sources, strict=True):
            if source < 0:
                continue
            destinations = set(wave)
            for position, neighbor in enumerate(graph[source]):
                if int(neighbor) in destinations:
                    weights[source, position] += 1
    return weights


def bfs_order(graph):
    n = len(graph)
    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    cursor = 0
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        todo = deque([start])
        while todo:
            node = todo.popleft()
            order[cursor] = node
            cursor += 1
            for neighbor in graph[node]:
                if neighbor >= 0 and not seen[neighbor]:
                    seen[neighbor] = True
                    todo.append(int(neighbor))
    permutation = np.empty(n, dtype=np.uint32)
    permutation[order] = np.arange(n, dtype=np.uint32)
    return permutation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--parents', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['rcm', 'gorder', 'porder', 'bfs', 'bnp', 'bnf'])
    args = parser.parse_args()
    graph = np.load(args.graph, mmap_mode='r')
    assert graph.ndim == 2 and graph.dtype == np.int32
    args.output.mkdir(parents=True, exist_ok=True)
    binary = args.output / 'graph.bin'
    if not binary.exists():
        with binary.open('wb') as handle:
            np.asarray(graph.shape, dtype='<u8').tofile(handle)
            np.asarray(graph, dtype='<i4').tofile(handle)
    stats_path = args.output/'baseline_build_times.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    for method in args.methods:
        start = time.perf_counter()
        if method == 'bfs':
            permutation = bfs_order(graph)
        else:
            weights = args.output / 'weights.bin'
            if method == 'porder' and not weights.exists():
                profile_weights(graph, json.loads(args.trace.read_text()),
                                json.loads(args.parents.read_text())).tofile(weights)
            native_output = args.output / f'{method}.bin'
            executable = ROOT / ('baselines_fast_native' if method == 'porder' else 'baselines_native')
            native_method = 'porder_fast' if method == 'porder' else method
            subprocess.run([str(executable), str(binary), native_method,
                            str(native_output), str(weights) if method == 'porder' else '-', '8' if method in ('bnp','bnf','starling_ldg') else '5'], check=True)
            permutation = np.fromfile(native_output, dtype=np.uint32)
        assert np.array_equal(np.sort(permutation), np.arange(len(graph)))
        np.save(args.output / f'{method}.npy', permutation)
        stats[method] = time.perf_counter() - start
        current_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        current_stats[method] = stats[method]
        stats_path.write_text(json.dumps(current_stats, indent=2))
        print(method, stats[method], flush=True)


if __name__ == '__main__':
    main()
