"""Bounded bitonic selection: explicit model extension, not recovered HAVEN RTL."""
import math


def select(scores, k, width=256):
    if type(width) is not int or width < 2 or width & (width - 1):
        raise ValueError('sorter width must be a power of two')
    if type(k) is not int or not 1 <= k < width or k > len(scores):
        raise ValueError('requires 1 <= k < width and k <= candidate count')
    if len({i for _, i in scores}) != len(scores):
        raise ValueError('duplicate candidate identity')
    if any(type(i) is not int or i < 0 or not math.isfinite(s) or s < 0 for s, i in scores):
        raise ValueError('invalid distance or identity')
    retained = []
    offset = comparisons = passes = 0
    sizes = []
    while offset < len(scores):
        take = min(width - len(retained), len(scores) - offset)
        work = retained + list(scores[offset:offset + take])
        sizes.append(len(work))
        offset += take
        work += [(math.inf, math.inf)] * (width - len(work))
        # Comparator network, independent of Python's reference sort.
        block = 2
        while block <= width:
            stride = block // 2
            while stride:
                for i in range(width):
                    j = i ^ stride
                    if j > i:
                        ascending = (i & block) == 0
                        if (work[i] > work[j]) == ascending:
                            work[i], work[j] = work[j], work[i]
                        comparisons += 1
                stride //= 2
            block *= 2
        retained = work[:min(k, offset)]
        passes += 1
    return retained, dict(passes=passes,comparators=comparisons,
                         max_entries=max(sizes),pass_entries=sizes,
                         width=width,k=k,timing_calibrated=False)
