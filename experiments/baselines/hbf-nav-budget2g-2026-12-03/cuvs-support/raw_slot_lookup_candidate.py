"""Unexecuted provider candidate; remote-only numerical validation required.

A CPU direct page-to-cache-slot table replaces sorted binary search only.
It is pageable host metadata, not a GPU allocation or pinned staging buffer.
No claim about speed until matched remote profiling and correctness gates pass.
"""
import numpy as np

def build_page_slots(cache_pages, number_of_pages):
    cache_pages = np.asarray(cache_pages, dtype=np.int64)
    assert np.all(cache_pages >= 0) and np.all(cache_pages < number_of_pages)
    assert np.all(cache_pages[1:] > cache_pages[:-1])
    assert len(cache_pages) < np.iinfo(np.int32).max
    # Empty-cache fast path is identical for every allocation and has no hits.
    if not len(cache_pages):
        return None
    table = np.full(number_of_pages, -1, dtype=np.int32)
    table[cache_pages] = np.arange(len(cache_pages), dtype=np.int32)
    return table

def lookup_page_slots(table, wanted_vector_ids, number_of_vectors):
    wanted = np.asarray(wanted_vector_ids, dtype=np.int64)
    valid = (wanted >= 0) & (wanted < number_of_vectors)
    slots = np.full(wanted.shape, -1, dtype=np.int32)
    if table is not None:
        assert table.shape == ((number_of_vectors + 1) // 2,)
        slots[valid] = table[wanted[valid] // 2]
    return slots, valid & (slots >= 0)

# Validation requirements before integration:
# - Exact slots/hits against existing searchsorted for valid IDs and UINTMAX tails.
# - Empty/full/mixed cache, B128 and at least4 chunks, forced hit and miss.
# - Same source_map, DMA fences, candidate scores and final exact IDs.
# - Record table.nbytes and setup cost separately; include lookups in service wall.
# - Recalibrate/freeze new source before any new independent-test measurements.
