# Conditional L3/P3 Python adapter (2026-11-24)

Import `hbf_model.py` from this directory; standard Python only, no GPU/network dependencies.
This is a range-level discrete-event conditional model, **not** full OCP/AXI/wire simulation, hardware prediction, or calibrated HBF. Existing simulator `performance_ready=false` is unchanged.

```python
from hbf_model import Config, HBFModel
model = HBFModel(Config(mode='P3', trace_limit=10000))
route_done_ps = measured_gpu_route_ps  # actual CUDA event elapsed, converted ns -> ps
model.advance_to(route_done_ps)
# Ranges are iterable of (byte_address:int, logical_nbytes:int), nbytes > 0.
# Entire fixed probe list becomes legally known here, independent of tile admission.
all_probe_ranges = ...  # derive from actual GPU route results
for ranges in explicitly_bounded_tiles(all_probe_ranges):
    result = model.read_ranges(ranges,
        at_ps=model.now_ps,
        known_at_ps=route_done_ps,  # known early, admitted late: NOT a dependency delay
        destination_capacity_bytes=charged_tile_workspace_bytes,
        compact=True)
    # materialize exact requested data only after result['completed_ps']; actual PCIe
    # materialization time is separately recorded, NEVER called 3 TB/s HBF latency.
    # Run the real GPU stage on that actual data and obtain actual CUDA event duration.
    model.advance_to(result['completed_ps'] + measured_gpu_stage_ps)
# Next graph addresses must be derived from real stage outputs, not fixed replay:
result2 = model.read_ranges(actual_next_ranges, at_ps=model.now_ps,
    known_at_ps=model.now_ps, parent_barriers=[result],
    destination_capacity_bytes=charged_tile_workspace_bytes, compact=True)
```

Time is integer picoseconds. `read_ranges`/`read_barrier` requires a drained prior barrier. It splits ranges at 4 KiB and charges each segment rounded outward to 64 B. It **does not deduplicate deliveries**; same-page pending/resident requests share sense. If caller legally coalesces/deduplicates, supply those ranges explicitly. Returned `delivery_bytes` counts rounded segments; `sense_bytes` counts full 4 KiB activations. `segments` carries actual logical ranges and visibility times in detailed mode. Input byte addresses must refer to nonoverlapping, documented structure arenas.

`known_at_ps` distinguishes address knowledge from `submit_ps`; setting it to route completion on all later IVF tiles prevents false dependency attribution. Delayed submission remains an implementation scheduling limitation and must be reported separately. This serial tiled runner does **not** establish optimal asynchronous performance. For true asynchronous exposure use `submit_ranges` at route completion, then `next_ready()` and `release()` while advancing logical GPU work; bounded receiver blocks excess ingress. Keep explicit final-destination capacity accounting.

Receiver release means the range has completed a charged local write to a **separately charged destination**; it does not imply GPU consumption. Destination may be an already budgeted tile workspace (do not add its bytes twice); receiver is an additional 64 MiB. `read_ranges` conservatively requires rounded delivered bytes <= declared destination capacity; if not, caller must tile explicitly. It never silently streams and discards data. Local write bandwidth defaults to **conditional** 3e12 B/s; sensitivity 0.6/3/6e12, not measured A6000 HBM bandwidth. GPU measurements and this model constitute a mixed conditional system.

`compact=True` drops completed per-request records and returns `segment_count`, `completion_order_address_sha256`, aggregate counter deltas, logical completion and empty segments/IDs. It retains only in-flight phase records plus bounded trace. Return `parent_barriers=[previous_result]` to validate compact causal completion; detailed `parent_ids=[id,...]` works only on retained records. Caller must ensure actual compute that generates addresses has also completed. Use bounded tiles: all request metadata for a single submitted tile is allocated before simulation. Default trace holds first `trace_limit` events **across the model lifetime**, later rows are counted but not saved. Optional `trace_sink(row)` receives all events for streaming JSONL; only enable specified query windows, and report exact window. Each query should retain actual outputs, phase records, bytes and timings independently.

Defaults: exact decimal 3e12 B/s link; P3 core aggregate 3e12 divided across 16 channels; 16 x 4 x 16 = 1024 banks; 2 x 4KiB buffers per bank; FIFO; 3us sense; bank sense serialized and held until core completion. `sense_core_overlap=True` releases bank on sense completion. Core and host link are distinct resources; core need not prevent resident-buffer host reads. L3 removes sense/core/bank limits, keeps receiver, link, local writes and causal address knowledge. No frontend command cap or MOCS credit throttle is imposed.
