"""Prepared diagnostic helper; no implicit GPU launch.

Call only inside an authorized remote smoke process after building a tiny graph
and PQ Dataset. Not a production loader or evidence of 25M feasibility.
"""
import ctypes
import gc
import socket


def load_probe(graph_path, pq_dataset, rows, degree, device_mr, existing_pinned_bytes=0):
    """Two loads: record exact graph allocation, then replace that allocation.

    device_mr must already enforce the shared 2GiB cap for live PQ/workspace.
    Caller must retain returned keeper until AFTER destroying returned index.
    """
    assert socket.gethostname().split('.')[0] in ('cloudsys01', 'cloudsys02')
    import cupy as cp
    import rmm
    from cuvs.neighbors import cagra
    expected = int(rows) * int(degree) * 4
    assert 0 < expected and expected + existing_pinned_bytes <= 8 * 1024**3
    assert rows <= 65536, 'Tiny structural probe only; never resident-load full25M graph'
    history = []
    def record(size, stream):
        ptr = device_mr.allocate(size, stream)
        history.append((int(size), int(ptr)))
        return ptr
    recorder = rmm.mr.CallbackMemoryResource(record, device_mr.deallocate)
    rmm.mr.set_current_device_resource(recorder)
    reference = None
    try:
        reference = cagra.Index()
        cagra.load(reference, str(graph_path))
        cp.cuda.runtime.deviceSynchronize()
        matches = [i for i, (size, _) in enumerate(history) if size == expected]
        assert len(matches) == 1, ('Ambiguous graph allocation', history)
        ordinal = matches[0]
        reference = None
        gc.collect()
        cp.cuda.runtime.deviceSynchronize()
    finally:
        reference = None
        gc.collect()
        cp.cuda.runtime.deviceSynchronize()
        rmm.mr.set_current_device_resource(device_mr)

    # cudart path is explicit on cloudsys; do not assume host/device addresses equal.
    rt = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
    rt.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    rt.cudaHostGetDevicePointer.restype = ctypes.c_int
    mapped, second = {}, []
    def allocate(size, stream):
        i = len(second)
        second.append(int(size))
        if i == ordinal:
            assert size == expected
            host = cp.cuda.runtime.hostAlloc(size, 2)  # cudaHostAllocMapped
            out = ctypes.c_void_p()
            err = rt.cudaHostGetDevicePointer(ctypes.byref(out), ctypes.c_void_p(host), 0)
            if err:
                cp.cuda.runtime.freeHost(host)
                raise RuntimeError(('cudaHostGetDevicePointer', err))
            mapped[int(out.value)] = (int(host), int(size))
            return int(out.value)
        return device_mr.allocate(size, stream)
    def deallocate(ptr, size, stream):
        if int(ptr) in mapped:
            host, actual = mapped.pop(int(ptr))
            assert size == actual
            cp.cuda.runtime.deviceSynchronize()
            cp.cuda.runtime.freeHost(host)
        else:
            device_mr.deallocate(ptr, size, stream)
    mapper = rmm.mr.CallbackMemoryResource(allocate, deallocate)
    rmm.mr.set_current_device_resource(mapper)
    index = None
    try:
        index = cagra.Index()
        cagra.load(index, str(graph_path))
        cp.cuda.runtime.deviceSynchronize()
        assert second == [size for size, _ in history], (history, second)
        assert len(mapped) == 1
        ptr = next(iter(mapped))
        attributes = cp.cuda.runtime.pointerGetAttributes(ptr)
        attrs = {name: int(getattr(attributes,name)) for name in ('type','device','devicePointer','hostPointer')}
        assert attrs['type'] == 1, attrs  # cudaMemoryTypeHost
        cagra.update_dataset(index, pq_dataset)
        cp.cuda.runtime.deviceSynchronize()
    except BaseException:
        index = None
        gc.collect()
        cp.cuda.runtime.deviceSynchronize()
        raise
    finally:
        rmm.mr.set_current_device_resource(device_mr)
    evidence = dict(graph_bytes=expected, allocation_ordinal=ordinal,
                    allocation_sequence=second, pointer_attributes=attrs,
                    host_pinned_bytes=expected,
                    status='load only; caller must validate search equivalence',
                    limitation='Python allocator diagnostic; no official out-of-core API claim')
    return index, (mapper, recorder, rt, mapped, pq_dataset), evidence
