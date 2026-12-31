"""Check the arithmetic and event order of the T237 paper example.

Run with python3 check_example.py. This is an assertion set over a synthetic
example. It does not import the simulator, time requests or read experiment data.
"""
from collections import Counter
from itertools import product

if not __debug__:
    raise RuntimeError("Run without -O so that all example checks are enabled.")

# The directory determines page order. Queries rank heads separately.
pages = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10),
         3: (11, 12, 13, 14), 4: (15,), 5: (1, 16)}
lists = {"P": (0, 1, 2), "Q": (3, 4), "Q_aux": (5,)}
X = {"q0": ("P",), "q1": ("Q", "P", "Q_aux")}
Y = {"q2": ("P",)}

def batch(selected):
    separate = [(q, page) for q, heads in selected.items()
                for h in heads for page in lists[h]]
    owners = {p: tuple(q for q in selected if h in selected[q])
              for h in lists for p in lists[h] if any(h in hs for hs in selected.values())}
    pairs = [(q, i) for p in owners for q in owners[p] for i in pages[p]]
    assert Counter(pairs) == Counter((q, i) for q, p in separate for i in pages[p])
    unique = {(q, i) for q, i in pairs}
    return list(owners), (len(separate), len(owners), 4 * len(owners),
                          len(pairs), len(unique), len({i for q, i in unique}))

x, counts = batch(X)
y, _ = batch(Y)
assert counts == (9, 6, 24, 27, 26, 16)
assert x == [0, 1, 2, 3, 4, 5] and y == [0, 1, 2]
print("X: separate reads, grouped reads, full KiB, query/row pairs,"
      " query/ID pairs, unique vector KiB =", counts)
groups = [tuple(pages_[i:i+2]) for pages_ in (x, y) for i in range(0, len(pages_), 2)]
assert groups == [(0, 1), (2, 3), (4, 5), (0, 1), (2,)]

# Each symbolic completion identifies its slot, use of the slot and location.
# The two credits here were chosen for hand calculation, not for sizing HBF.
pending = set()
def issue(key):
    assert key not in pending and len(pending) < 2
    pending.add(key)
def ack(key):
    if key not in pending:
        return False
    pending.remove(key)
    return True

a0, a1, b2, b3, c4 = (0,1,0), (0,1,1), (1,1,0), (1,1,1), (0,2,0)
issue(a0)
issue(a1)
assert ack(a0) and not ack(a0)
issue(b2)
assert ack(b2)
issue(b3)
assert len(pending) == 2 and ack(a1)
assert 2 - len(pending) == 1 and b3 in pending
# With A and B holding both slots and p1 now complete, C still needs A's release.
def may_issue(free_slot, below_group_limit, address_ready, credit, submissions_open):
    return all((free_slot, below_group_limit, address_ready, credit, submissions_open))
assert not may_issue(False, False, True, True, True)
assert may_issue(True, True, True, True, True)  # after score and Top-10 update
issue(c4)
assert not ack(a0) and c4 in pending  # old completion cannot free a current credit
assert ack(b3) and ack(c4)
# Complete the other batch and the partially filled last group.
for key in [(0,2,1), (1,2,0), (1,2,1), (0,3,0)]:
    issue(key)
    assert ack(key)
assert not pending
assert not may_issue(True, False, True, True, True)  # four slots, three active
assert not may_issue(True, True, True, True, False)  # refresh pool paused submissions

# Refresh boundaries. Used includes already admitted but unfinished reads.
def can_still_read(used, limit=100000):
    return used + 1 + 256 <= limit
assert can_still_read(99743) and not can_still_read(99744)
assert 256 * 4 == 1024  # KiB per block
# Conditional earliest start for one group. Ranks are illustrative, not times.
# All other scheduling decisions are held fixed for this one comparison.
for last_reread, last_forward, gpu_free in product(range(5), repeat=3):
    if last_forward >= last_reread:
        continue
    early = max(last_forward, gpu_free) < max(last_reread, gpu_free)
    assert early == (gpu_free < last_reread)
# Realistic order of magnitude, used in the plan only for a counterexample.
group_pages = 1024**3 // 4096
assert group_pages == 262144 and group_pages - 20000 == 242144
# At whole-window granularity, a single remaining window is attainable.
# Include the first (erase + first program) decision in the step count.
windows = [0] + [32] * 199 + [16]
assert len(windows) < 256 and 6400 - sum(windows) == 16
assert 128 - 31 == 97 and 128 - 32 == 96
assert 6790201440 + (128 + 32) * 1024**2 == 6957973600
assert round((7 * 1024**3 - 6957973600) / 1024**2, 2) == 532.36
print("PASS: ownership, slots, stale completions, refresh threshold and hidden wait")
