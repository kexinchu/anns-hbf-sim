"""Offline, equal-budget selections for one simultaneously revealed cold demand gate.

Let d[b] be the number of distinct demanded physical pages on bank b and e[b] the
number eligible for early fetch. Residual depth h is achievable exactly when every
max(d[b]-h,0) <= e[b] and their sum is at most the issue budget. Necessary removals
on different banks are disjoint, so picking that many on each bank proves sufficiency.

After the demand gate opens, a bank with r pages completes one sense each 60,000
ticks. For channel c its work-conserving finish tick is the maximum, over existing
sense waves j, of j*60,000 + 64*sum_b_in_c(max(r[b]-j+1,0)). This follows by
serializing the pages that must return at or after the jth arrival time. Removing
the deepest available bank layer in a channel minimizes every such suffix count
for a given removal count. Once the optimal depth cap's mandatory removals are
made, give remaining tickets to the slowest channel that can still remove a page.
This minimizes maximum channel finish: for any attainable deadline, no ticket
goes to an already-compliant channel while a late channel can still improve.

These are perfect-readiness addresses. The physical runs submit them at measured
release ticks, charge all physical reads, and independently check the readiness
assumption. Late releases need not realize that lower bound.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT=Path("build/bank30/oracle")
BANKS=20_000
CHANNELS=16
SENSE=60_000
TRANSFER=64


@lru_cache(None)
def _library():
    source=HERE/"oracle.cpp"
    OUTPUT.mkdir(parents=True,exist_ok=True)
    library=OUTPUT/"choose.so"
    if not library.exists() or library.stat().st_mtime_ns < source.stat().st_mtime_ns:
        temp=OUTPUT/f"choose.{os.getpid()}.so"
        subprocess.run(["c++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",
                        str(source),"-o",str(temp)],check=True)
        temp.replace(library)
    fn=ctypes.CDLL(str(library.resolve())).choose
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn


def _pages(value):
    ids=np.asarray(value)
    if ids.ndim!=1 or (ids.size and (ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=2**31)):
        raise ValueError("expected nonnegative physical page IDs in int32 range")
    return np.ascontiguousarray(ids,dtype="i4")


def select_pages(required,budget,eligible=None):
    """Minimize (maximum residual bank depth, residual transfer finish tick), in that order.

    The known final demand and optional early-visible set are physical addresses. The
    oracle anticipates final scoring. It may spend at most budget distinct hints.
    Feasible for a single gate with at most 20,000 simultaneously issued demand pages.
    """
    need=np.unique(_pages(required))
    if budget<0 or int(budget)!=budget or len(need)>BANKS:
        raise ValueError("invalid budget or a demand gate larger than global QD")
    allow=np.ones(len(need),"u1") if eligible is None else np.isin(need,_pages(eligible)).astype("u1")
    cap=min(int(budget),len(need))
    out=np.empty(cap,"i4")
    length=_library()(need.ctypes.data,allow.ctypes.data,len(need),cap,out.ctypes.data)
    if length<0:
        raise RuntimeError(f"invalid oracle state ({length})")
    return out[:length]


def assign_slots(picks,previous_release_since_ns):
    """Use earliest recorded release opportunities, retaining ties and their multiplicity."""
    times=np.asarray(previous_release_since_ns,dtype="i8")
    ids=_pages(picks)
    if times.ndim!=1 or len(ids)>len(times) or np.any(times<0) or np.any(np.diff(times)<0):
        raise ValueError("expected one sorted publication time per original hint")
    return ids,times[:len(ids)]


def pad_to_budget(picks,required,previous_hints):
    """Strict equal-traffic sensitivity: append original, genuinely unneeded physical reads."""
    ids=_pages(picks)
    old=_pages(previous_hints)
    remaining=len(old)-len(ids)
    if remaining<0 or len(np.unique(old))!=len(old):
        raise ValueError("invalid previous hint budget")
    if not remaining:
        return ids
    dead=old[~np.isin(old,np.union1d(required,ids))]
    if len(dead)<remaining:
        raise ValueError("insufficient prior waste for equal-traffic padding")
    return np.r_[ids,dead[:remaining]]


def residual(pages):
    """Independent tick-level completion for a demand-only gate with no other HBF traffic."""
    pages=np.unique(_pages(pages))
    if len(pages)>BANKS:
        raise ValueError("closed form requires simultaneous issue")
    banks,counts=np.unique(pages%BANKS,return_counts=True)
    depth=int(counts.max(initial=0))
    tail=0
    for channel in range(CHANNELS):
        count=counts[banks%CHANNELS==channel]
        for d in range(1,int(count.max(initial=0))+1):
            backlog=int(np.maximum(count-d+1,0).sum())
            tail=max(tail,d*SENSE+TRANSFER*backlog)
    return depth,tail
