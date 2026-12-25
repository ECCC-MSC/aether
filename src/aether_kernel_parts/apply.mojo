"""COO / CSR / GPU apply kernels."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from aether_kernel_parts.common import _writable_1d, _nworkers
from max.algorithm import parallelize


def apply_weights(
    flat_obj: PythonObject,
    row_obj: PythonObject,
    col_obj: PythonObject,
    weight_obj: PythonObject,
    n_dst_obj: PythonObject,
    extrap_value_obj: PythonObject,
) raises -> PythonObject:
    """Parallel apply: over fields when multi-field, else over nnz chunks."""
    var np = Python.import_module("numpy")
    var flat2d = np.ascontiguousarray(flat_obj, dtype=np.float64)
    if Int(py=flat2d.ndim) == 1:
        flat2d = flat2d.reshape(Python.tuple(1, Int(py=flat2d.shape[0])))
    var n_fields = Int(py=flat2d.shape[0])
    var n_src = Int(py=flat2d.shape[1])
    var flat = _writable_1d(np, flat2d, np.float64)
    var row = _writable_1d(np, row_obj, np.int64)
    var col = _writable_1d(np, col_obj, np.int64)
    var weight = _writable_1d(np, weight_obj, np.float64)
    var nnz = Int(py=row.shape[0])
    var n_dst = Int(py=n_dst_obj)
    var extrap_value = Float64(py=extrap_value_obj)

    var out = np.zeros(Python.tuple(n_fields, n_dst), dtype=np.float64)
    var out_flat = out.reshape(-1)
    var touched = np.zeros(n_dst, dtype=np.uint8)

    var flat_s = from_numpy_array[DType.float64](flat)
    var out_s = from_numpy_array[DType.float64](out_flat)
    var row_s = from_numpy_array[DType.int64](row)
    var col_s = from_numpy_array[DType.int64](col)
    var w_s = from_numpy_array[DType.float64](weight)
    var touch_s = from_numpy_array[DType.uint8](touched)

    # Mark touched (serial — tiny)
    var k = 0
    while k < nnz:
        touch_s[Int(row_s[k])] = 1
        k += 1

    var flat_p = flat_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()
    var row_p = row_s.unsafe_ptr()
    var col_p = col_s.unsafe_ptr()
    var w_p = w_s.unsafe_ptr()

    if n_fields > 1:
        var workers = _nworkers(n_fields)

        def work_field(f: Int) {col_p, flat_p, n_dst, n_src, nnz, out_p, row_p, w_p}:
            var kk = 0
            while kk < nnz:
                var r = Int(row_p[unsafe_offset=kk])
                var c = Int(col_p[unsafe_offset=kk])
                var ww = w_p[unsafe_offset=kk]
                var oi = f * n_dst + r
                var si = f * n_src + c
                out_p[unsafe_offset=oi] = out_p[unsafe_offset=oi] + ww * flat_p[
                    unsafe_offset=si
                ]
                kk += 1

        parallelize(work_field, n_fields, workers)
    elif nnz > 8192:
        # Single field: private per-worker buffers, then reduce (no dest races).
        var workers = _nworkers(64)
        if workers > nnz:
            workers = nnz
        if workers < 1:
            workers = 1
        var locals = np.zeros(Python.tuple(workers, n_dst), dtype=np.float64)
        var loc_flat = locals.reshape(-1)
        var loc_s = from_numpy_array[DType.float64](loc_flat)
        var loc_p = loc_s.unsafe_ptr()
        var chunk = (nnz + workers - 1) // workers
        if chunk < 1:
            chunk = 1

        def work_nnz(w: Int) {chunk, col_p, flat_p, loc_p, n_dst, nnz, row_p, w_p}:
            var k0 = w * chunk
            var k1 = k0 + chunk
            if k1 > nnz:
                k1 = nnz
            var base = w * n_dst
            var kk = k0
            while kk < k1:
                var r = Int(row_p[unsafe_offset=kk])
                var c = Int(col_p[unsafe_offset=kk])
                var ww = w_p[unsafe_offset=kk]
                var oi = base + r
                loc_p[unsafe_offset=oi] = loc_p[unsafe_offset=oi] + ww * flat_p[
                    unsafe_offset=c
                ]
                kk += 1

        parallelize(work_nnz, workers, workers)
        var w2 = 0
        while w2 < workers:
            var i2 = 0
            while i2 < n_dst:
                out_p[unsafe_offset=i2] = out_p[unsafe_offset=i2] + loc_p[
                    unsafe_offset=w2 * n_dst + i2
                ]
                i2 += 1
            w2 += 1
        var guard_loc = len(loc_s)
        if guard_loc < 0:
            raise Error("apply_weights: impossible local span")
    else:
        var kk = 0
        while kk < nnz:
            var r = Int(row_p[unsafe_offset=kk])
            var c = Int(col_p[unsafe_offset=kk])
            var ww = w_p[unsafe_offset=kk]
            out_p[unsafe_offset=r] = out_p[unsafe_offset=r] + ww * flat_p[
                unsafe_offset=c
            ]
            kk += 1

    var f = 0
    while f < n_fields:
        var i2 = 0
        while i2 < n_dst:
            if Int(touch_s[i2]) == 0:
                out_s[f * n_dst + i2] = extrap_value
            i2 += 1
        f += 1

    # Keep every borrowed numpy array alive past the kernel loops.
    var guard = len(flat_s) + len(row_s) + len(col_s) + len(w_s)
    guard += len(out_s) + len(touch_s)
    if guard < 0:
        raise Error("apply_weights: impossible span length")

    return out


def _apply_csr_loop[idx_t: DType](
    np: PythonObject,
    flat64: PythonObject,
    indptr: PythonObject,
    indices: PythonObject,
    data64: PythonObject,
    n_fields: Int,
    n_src: Int,
    n_dst: Int,
    extrap_value: Float64,
) raises -> PythonObject:
    var Ap_s = from_numpy_array[DType.int64](indptr)
    var Aj_s = from_numpy_array[idx_t](indices)
    var Ax64_s = from_numpy_array[DType.float64](data64)
    var Ap = Ap_s.unsafe_ptr()
    var Aj = Aj_s.unsafe_ptr()
    var Ax64 = Ax64_s.unsafe_ptr()
    var workers = _nworkers(n_dst)
    if workers < 1:
        workers = 1
    var row_chunk = (n_dst + workers - 1) // workers
    if row_chunk < 1:
        row_chunk = 1

    if n_fields == 1:
        var Xx64_s = from_numpy_array[DType.float64](
            _writable_1d(np, flat64, np.float64)
        )
        var out64 = np.zeros(n_dst, dtype=np.float64)
        var Yx64_s = from_numpy_array[DType.float64](out64)
        var Xx64 = Xx64_s.unsafe_ptr()
        var Yx64 = Yx64_s.unsafe_ptr()

        def work_row_f64(w: Int) {Aj, Ap, Ax64, Xx64, Yx64, n_dst, row_chunk}:
            var i0 = w * row_chunk
            var i1 = i0 + row_chunk
            if i1 > n_dst:
                i1 = n_dst
            var i = i0
            while i < i1:
                var acc = Float64(0.0)
                var jj = Int(Ap[unsafe_offset=i])
                var jend = Int(Ap[unsafe_offset = i + 1])
                while jj < jend:
                    var j = Int(Aj[unsafe_offset=jj])
                    acc = acc + Ax64[unsafe_offset=jj] * Xx64[unsafe_offset=j]
                    jj += 1
                Yx64[unsafe_offset=i] = acc
                i += 1

        parallelize(work_row_f64, workers, workers)
        var ei64 = 0
        while ei64 < n_dst:
            if Int(Ap[unsafe_offset=ei64]) == Int(Ap[unsafe_offset = ei64 + 1]):
                Yx64[unsafe_offset=ei64] = extrap_value
            ei64 += 1
        var guard64 = len(Ap_s) + len(Aj_s) + len(Ax64_s) + len(Xx64_s) + len(Yx64_s)
        if guard64 < 0:
            raise Error("apply_weights_csr: impossible span length")
        return out64.reshape(Python.tuple(1, n_dst))

    var out_m64 = np.zeros(Python.tuple(n_fields, n_dst), dtype=np.float64)
    var flat_m64 = _writable_1d(np, flat64, np.float64)
    var out_m64_1 = _writable_1d(np, out_m64, np.float64)
    var Xx64_s2 = from_numpy_array[DType.float64](flat_m64)
    var Yx64_s2 = from_numpy_array[DType.float64](out_m64_1)
    var Xx64_2 = Xx64_s2.unsafe_ptr()
    var Yx64_2 = Yx64_s2.unsafe_ptr()

    if n_fields == 2:
        def work_row2_f64(w: Int) {Aj, Ap, Ax64, Xx64_2, Yx64_2, extrap_value, n_dst, n_src, row_chunk}:
            var i0 = w * row_chunk
            var i1 = i0 + row_chunk
            if i1 > n_dst:
                i1 = n_dst
            var i = i0
            while i < i1:
                var jj = Int(Ap[unsafe_offset=i])
                var jend = Int(Ap[unsafe_offset = i + 1])
                if jj == jend:
                    Yx64_2[unsafe_offset=i] = extrap_value
                    Yx64_2[unsafe_offset = n_dst + i] = extrap_value
                else:
                    var acc0 = Float64(0.0)
                    var acc1 = Float64(0.0)
                    while jj < jend:
                        var j = Int(Aj[unsafe_offset=jj])
                        var a = Ax64[unsafe_offset=jj]
                        acc0 = acc0 + a * Xx64_2[unsafe_offset=j]
                        acc1 = acc1 + a * Xx64_2[unsafe_offset = n_src + j]
                        jj += 1
                    Yx64_2[unsafe_offset=i] = acc0
                    Yx64_2[unsafe_offset = n_dst + i] = acc1
                i += 1

        parallelize(work_row2_f64, workers, workers)
    else:
        var field_workers64 = _nworkers(n_fields)

        def work_field_f64(f: Int) {Aj, Ap, Ax64, Xx64_2, Yx64_2, extrap_value, n_dst, n_src}:
            var xbase = f * n_src
            var ybase = f * n_dst
            var i = 0
            while i < n_dst:
                var jj = Int(Ap[unsafe_offset=i])
                var jend = Int(Ap[unsafe_offset = i + 1])
                if jj == jend:
                    Yx64_2[unsafe_offset = ybase + i] = extrap_value
                else:
                    var acc = Float64(0.0)
                    while jj < jend:
                        var j = Int(Aj[unsafe_offset=jj])
                        acc = (
                            acc
                            + Ax64[unsafe_offset=jj]
                            * Xx64_2[unsafe_offset = xbase + j]
                        )
                        jj += 1
                    Yx64_2[unsafe_offset = ybase + i] = acc
                i += 1

        parallelize(work_field_f64, n_fields, field_workers64)
    var guard_m64 = len(Ap_s) + len(Aj_s) + len(Ax64_s) + len(Xx64_s2) + len(
        Yx64_s2
    )
    if guard_m64 < 0:
        raise Error("apply_weights_csr: impossible span length")
    return out_m64


def apply_weights_csr(
    flat_obj: PythonObject,
    indptr_obj: PythonObject,
    indices_obj: PythonObject,
    data_obj: PythonObject,
    extrap_value_obj: PythonObject,
) raises -> PythonObject:
    """CSR SpMV / SpMM in float64 (SciPy sparsetools csr_matvec / csr_matvecs).

    ``flat`` is ``(n_fields, n_src)`` C-contiguous. Inputs are promoted to
    float64; Python casts the result to the requested apply dtype (#44).
    ``indices`` may be ``int32`` (compact mmap packs) or ``int64``.
    Multi-RHS uses SciPy's ``(n, n_vecs)`` layout internally (row-parallel,
    no per-worker scratch). Empty CSR rows receive ``extrap_value``.
    """
    var np = Python.import_module("numpy")
    var flat_in = np.ascontiguousarray(flat_obj)
    if Int(py=flat_in.ndim) == 1:
        flat_in = flat_in.reshape(Python.tuple(1, Int(py=flat_in.shape[0])))
    var n_fields = Int(py=flat_in.shape[0])
    var n_src = Int(py=flat_in.shape[1])
    var indptr = _writable_1d(np, indptr_obj, np.int64)
    var n_dst = Int(py=indptr.shape[0]) - 1
    if n_dst < 0:
        raise Error("apply_weights_csr: indptr length < 1")
    var extrap_value = Float64(py=extrap_value_obj)
    var data64 = _writable_1d(np, data_obj, np.float64)
    var flat64 = np.ascontiguousarray(flat_in, dtype=np.float64)
    var is_i32 = Int(py=np.asarray(indices_obj).dtype.itemsize) == 4
    if is_i32:
        var indices32 = _writable_1d(np, indices_obj, np.int32)
        return _apply_csr_loop[DType.int32](
            np, flat64, indptr, indices32, data64, n_fields, n_src, n_dst, extrap_value
        )
    var indices64 = _writable_1d(np, indices_obj, np.int64)
    return _apply_csr_loop[DType.int64](
        np, flat64, indptr, indices64, data64, n_fields, n_src, n_dst, extrap_value
    )


def apply_weights_gpu(
    flat_obj: PythonObject,
    row_obj: PythonObject,
    col_obj: PythonObject,
    weight_obj: PythonObject,
    n_dst_obj: PythonObject,
    extrap_value_obj: PythonObject,
) raises -> PythonObject:
    _ = flat_obj
    _ = row_obj
    _ = col_obj
    _ = weight_obj
    _ = n_dst_obj
    _ = extrap_value_obj
    return Python.none()
