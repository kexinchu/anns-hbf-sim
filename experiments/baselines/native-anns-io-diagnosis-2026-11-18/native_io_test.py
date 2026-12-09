"""Remote-only tiny deterministic native O_DIRECT correctness tests; no GPU."""
import argparse
import concurrent.futures as futures
import ctypes as C
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import resource
import subprocess
import sys
import threading
import time

assert socket.gethostname() == 'kexin-server', 'CPU tests execute remotely only'
import numpy as np

P=4096
FILE=1<<38
STAT_FIELDS='pages hits extents read_bytes start_ns done_ns error events_written cache_entries cache_capacity'.split()
EVENT_FIELDS='enqueue_ns start_ns read_begin_ns read_end_ns copy_end_ns disk first_page length_pages requested_pages worker'.split()
class Stats(C.Structure):
    _fields_=[(x,C.c_uint64) for x in STAT_FIELDS]
class Event(C.Structure):
    _fields_=[(x,C.c_uint64) for x in EVENT_FIELDS]
TEL_FIELDS='version backend worker_budget actual_threads inflight_limit buffer_bytes build_wall_ns build_cpu_ns submit_wall_ns submit_cpu_ns credit_wait_wall_ns credit_wait_cpu_ns drain_wait_wall_ns drain_wait_cpu_ns caller_cpu_ns details_written'.split()
DETAIL_FIELDS='eligible_ns admitted_ns queue_depth_at_admit read_cpu_ns read_syscall_wall_ns read_syscall_calls copy_cpu_ns copy_wall_ns cache_put_cpu_ns cache_put_wall_ns submit_cpu_share_ns reap_cpu_share_ns completion_observed_ns submit_batch_size backend buffer_slot'.split()
class Telemetry(C.Structure):
    _fields_=[(x,C.c_uint64) for x in TEL_FIELDS]
RESOURCE_FIELDS="version backend registered_files registered_buffers registered_buffer_bytes ring_mapping_bytes ring_mapping_page_bytes sq_entries cq_entries setup_wall_ns register_wall_ns memlock_soft memlock_hard buffer_bytes kernel_extra_bytes reserved".split()
class Resources(C.Structure):
    _fields_=[(x,C.c_uint64) for x in RESOURCE_FIELDS]
class Detail(C.Structure):
    _fields_=[(x,C.c_uint64) for x in DETAIL_FIELDS]
assert C.sizeof(Stats)==C.sizeof(Event)==80
assert C.sizeof(Telemetry)==C.sizeof(Detail)==128

ap=argparse.ArgumentParser()
ap.add_argument('--lib',default=str(Path(__file__).with_name('native_io.so')))
ap.add_argument('--output',default=str(Path(__file__).with_name('IO_TEST_RESULT.json')))
ap.add_argument('--backend',type=int,choices=[0,1,2,3,4],required=True)
ap.add_argument("--slots",type=int,default=4)
ap.add_argument("--failure-probe",nargs=3)
a=ap.parse_args()
lib=C.CDLL(a.lib,use_errno=True)
lib.io_create.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64]
lib.io_create.restype=C.c_void_p
lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int]
lib.io_create_ex.restype=C.c_void_p
lib.io_get_resources.argtypes=[C.c_void_p,C.POINTER(Resources)]
lib.io_get_resources.restype=C.c_int
lib.io_destroy.argtypes=[C.c_void_p]
lib.io_destroy.restype=None
lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(Stats),C.POINTER(Event),C.c_size_t]
lib.io_read.restype=C.c_int
lib.io_read_ex.argtypes=lib.io_read.argtypes+[C.POINTER(Telemetry),C.POINTER(Detail),C.c_size_t]
lib.io_read_ex.restype=C.c_int
lib.gather_records.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t]
lib.gather_records.restype=None

if a.failure_probe:
    first,second,cap=a.failure_probe
    resource.setrlimit(resource.RLIMIT_MEMLOCK,(int(cap),resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]))
    nfds=len(os.listdir('/proc/self/fd'))
    for _ in range(3):
        ctx=lib.io_create_ex(os.fsencode(first),os.fsencode(second),4,0,4,4)
        assert not ctx, 'fixed registration unexpectedly succeeded with restrictive memlock'
        assert C.get_errno() in (errno.ENOMEM,errno.EPERM),C.get_errno()
        assert len(os.listdir('/proc/self/fd'))==nfds,'fd leak after registration failure'
    print(json.dumps(dict(pass_=True,memlock_bytes=int(cap),errno=C.get_errno(),iterations=3)))
    sys.exit(0)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
results=[]
resource_snapshots=[]
started=time.monotonic_ns()
with tempfile.TemporaryDirectory(prefix='native-io-test-',dir='/tmp') as td:
    td=Path(td)
    paths=[td/'file0.bin',td/'file1.bin']
    contents=[]
    for disk,path in enumerate(paths):
        data=np.empty((64,P),'u1')
        for page in range(64):data[page]=(np.arange(P,dtype=np.uint32)*7+page*17+disk*73)%256
        path.write_bytes(data.tobytes());contents.append(data)
    short=td/'short.bin';short.write_bytes(contents[0][0,:512].tobytes())
    def create(cache=0,workers=None,other=None):
        workers=workers or a.slots
        ctx=lib.io_create_ex(os.fsencode(paths[0]),os.fsencode(other or paths[1]),workers,cache,a.backend,workers)
        assert ctx, ('io_create',C.get_errno())
        res=Resources();assert lib.io_get_resources(ctx,C.byref(res))==0
        vals={k:int(getattr(res,k)) for k in RESOURCE_FIELDS};resource_snapshots.append(vals)
        assert res.backend==a.backend and res.version==1 and res.buffer_bytes==workers*1024*1024
        assert res.registered_files==(2 if a.backend>=3 else 0)
        assert res.registered_buffers==(workers if a.backend>=4 else 0)
        assert res.registered_buffer_bytes==(workers*1024*1024 if a.backend>=4 else 0)
        if a.backend>=2:
            assert res.ring_mapping_page_bytes>=res.ring_mapping_bytes>0
            assert res.sq_entries>=workers and res.cq_entries>=workers
        return ctx
    def expected(keys):
        return np.stack([contents[int(k)//FILE][int(k)%FILE] for k in keys]) if len(keys) else np.empty((0,P),'u1')
    def read(ctx,keys,gap=0,extent=16,events_cap=None,success=True):
        keys=np.asarray(keys,dtype='u8');out=np.full((len(keys),P),219,'u1')
        cap=len(keys) if events_cap is None else events_cap
        events=(Event*cap)();st=Stats();tel=Telemetry();details=(Detail*cap)()
        before=time.monotonic_ns()
        rc=lib.io_read_ex(ctx,keys.ctypes.data,len(keys),out.ctypes.data,gap,extent,C.byref(st),events,cap,C.byref(tel),details,cap)
        after=time.monotonic_ns()
        assert before<=st.start_ns<=st.done_ns<=after
        assert st.events_written<=cap and st.events_written<=st.extents
        for e in events[:st.events_written]:
            assert st.start_ns<=e.enqueue_ns<=e.start_ns<=e.read_begin_ns<=e.read_end_ns<=e.copy_end_ns<=st.done_ns
            assert e.length_pages<=extent and e.requested_pages<=e.length_pages
        if rc==0 or st.extents:
            assert tel.version==1 and tel.backend==a.backend and tel.details_written==st.events_written
            assert tel.actual_threads==(2 if a.backend>=2 else a.slots)
            assert tel.inflight_limit==a.slots and tel.buffer_bytes==a.slots*1024*1024
            assert tel.build_cpu_ns+tel.submit_cpu_ns+tel.drain_wait_cpu_ns<=tel.caller_cpu_ns
            assert tel.credit_wait_wall_ns<=tel.submit_wall_ns and tel.drain_wait_wall_ns<=st.done_ns-st.start_ns
        for e,d in zip(events[:st.events_written],details[:tel.details_written]):
            assert d.eligible_ns==e.enqueue_ns and d.eligible_ns<=d.admitted_ns<=e.start_ns
            assert d.completion_observed_ns==e.read_end_ns and d.backend==a.backend and d.buffer_slot<a.slots
            if a.backend>=2:
                assert e.worker==e.disk and d.read_syscall_calls==d.read_cpu_ns==d.read_syscall_wall_ns==0
                assert d.submit_batch_size>=1
            else:
                assert d.read_syscall_calls>=1 and d.submit_batch_size==1
                if a.backend==1:assert (e.worker<(a.slots+1)//2)==(e.disk==0)
        if success:
            assert rc==0 and st.error==0,(rc,st.error)
            assert np.array_equal(out,expected(keys)),'output mismatch'
        else:
            assert rc==-1 and st.error!=0,(rc,st.error)
        return out,st,events
    def record(name,**detail):results.append(dict(name=name,pass_=True,**detail))

    ctx=create()
    try:
        keys=[0,1,4,FILE,FILE+2,FILE+3]
        _,s,_=read(ctx,keys)
        assert s.pages==6 and s.hits==0 and s.extents==4 and s.read_bytes==6*P
        record('two_namespaces_and_adjacent_coalescing',extents=int(s.extents),bytes=int(s.read_bytes))
        _,s,e=read(ctx,[7,9,12,FILE+7,FILE+9],gap=1,extent=4)
        assert s.extents==3 and s.read_bytes==7*P
        assert [(int(x.disk),int(x.first_page),int(x.length_pages)) for x in e[:s.events_written]]==[(0,7,3),(1,7,3),(0,12,1)]
        record('gap_reads_charged_and_file_boundary',extents=int(s.extents),bytes=int(s.read_bytes))
        _,s,e=read(ctx,[0,1,2,FILE,FILE+1,FILE+2],extent=1)
        assert [(int(x.disk),int(x.first_page)) for x in e[:s.events_written]]==[(0,0),(1,0),(0,1),(1,1),(0,2),(1,2)]
        record('dual_disk_round_robin_preserves_per_disk_address_order')
        pages,s,_=read(ctx,[0,1,4,5])
        indices=np.array([0,2,1],dtype='i8');within=np.array([4090,4080,32],dtype='i8');raw=np.zeros((3,132),'u1')
        lib.gather_records(pages.ctypes.data,indices.ctypes.data,within.ctypes.data,raw.ctypes.data,3)
        for i,(idx,off) in enumerate(zip(indices,within)):
            assert np.array_equal(raw[i],pages.ravel()[idx*P+off:idx*P+off+132])
        assert np.array_equal(raw[0],np.r_[contents[0][0,4090:],contents[0][1,:126]])
        record('132byte_crosspage_and_non_crossing_gather')
        _,s,_=read(ctx,[0,2,4,6,8],events_cap=2)
        assert s.extents==5 and s.events_written==2 and s.read_bytes==5*P
        record('truncated_event_array_preserves_full_read')
        _,s,_=read(ctx,[])
        assert s.pages==s.extents==s.read_bytes==0
        record('empty_read')
        for keys in ([1,0],[0,0],[2*FILE]):
            _,s,_=read(ctx,keys,success=False)
            assert s.error==errno.EINVAL and s.extents==0
        record('invalid_keys_rejected_before_submission')
        barrier=threading.Barrier(8)
        def concurrent(i):
            keys=list(range(i,48,8))+[FILE+j for j in range(i,48,8)]
            barrier.wait(timeout=10)
            _,s,_=read(ctx,keys,gap=2,extent=16)
            return dict(caller=i,pages=int(s.pages),extents=int(s.extents),bytes=int(s.read_bytes))
        with futures.ThreadPoolExecutor(max_workers=8) as pool:
            concurrent_results=list(pool.map(concurrent,range(8)))
        record('eight_concurrent_callers',callers=concurrent_results)
        _,s,_=read(ctx,[FILE+i for i in range(64)],extent=1)
        assert s.read_bytes==64*P and s.extents==64
        record('single_disk_more_than_queue_capacity_drains')
    finally:lib.io_destroy(ctx)

    ctx=create(cache=8*4160)
    try:
        keys=[0,2,FILE,FILE+2]
        _,first,_=read(ctx,keys);_,second,_=read(ctx,keys)
        assert first.hits==0 and second.hits==4 and second.extents==second.read_bytes==0
        assert second.cache_capacity==8 and second.cache_entries==4
        record('cold_then_warm_cache_and_namespaces',capacity=int(second.cache_capacity))
    finally:lib.io_destroy(ctx)
    ctx=create(cache=2*4160)
    try:
        read(ctx,[0,1]);_,s,_=read(ctx,[0]);assert s.hits==1
        read(ctx,[2]);_,s,_=read(ctx,[1]);assert s.hits==0 and s.read_bytes==P and s.cache_entries==2
        # Repeated replacements exercise hash deletion/tombstone rebuilding.
        for i in range(40):read(ctx,[i%32])
        record('tiny_cache_lru_eviction_and_hash_rebuild',capacity=2)
    finally:lib.io_destroy(ctx)
    ctx=create(other=short)
    try:
        _,s,_=read(ctx,[0,FILE],success=False)
        assert s.error==errno.EIO and s.read_bytes==P+512 and s.events_written==2
        read(ctx,[1])
        _,s,_=read(ctx,[FILE+1],success=False)
        assert s.error==errno.EIO and s.read_bytes==0
        read(ctx,[2])
        record('short_read_eof_drain_and_reuse',short_bytes=512)
    finally:lib.io_destroy(ctx)

    # Repeated create/read/destroy verifies registrations release and descriptors close.
    baseline_fds=len(os.listdir('/proc/self/fd'))
    for _ in range(12):
        ctx=create()
        try:read(ctx,[0,FILE+1])
        finally:lib.io_destroy(ctx)
        assert len(os.listdir('/proc/self/fd'))==baseline_fds
    record('repeated_registered_lifecycle_no_fd_leak',iterations=12)
    for _ in range(3):
        ctx=lib.io_create_ex(os.fsencode(paths[0]),os.fsencode(td/'absent'),4,0,a.backend,4)
        assert not ctx and C.get_errno()==errno.ENOENT
        assert len(os.listdir('/proc/self/fd'))==baseline_fds
    record('failed_second_open_cleanup')
    if a.backend==4:
        probes=[]
        for cap in [0,3*1024*1024]:
            run=subprocess.run([sys.executable,__file__,'--lib',a.lib,'--backend','4','--failure-probe',str(paths[0]),str(paths[1]),str(cap)],capture_output=True,text=True,timeout=20)
            assert run.returncode==0,(run.stdout,run.stderr)
            probes.append(json.loads(run.stdout))
        record('registration_failure_memlock_cleanup',probes=probes)
    record('resource_registration_counts_verified',resources=resource_snapshots[0])

result=dict(complete=True,host=socket.gethostname(),scope='tiny CPU-only deterministic real O_DIRECT tests; no GPU or corpus data',
    backend=a.backend,slots=a.slots,script_sha256=sha(__file__),library_sha256=sha(a.lib),source_sha256=sha(Path(__file__).with_name('native_io.cpp')),uring_header_sha256=sha(Path(__file__).with_name('raw_uring.hpp')),
    resources=resource_snapshots[0],elapsed_ns=time.monotonic_ns()-started,tests=results,count=len(results))
Path(a.output).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
