"""Vertical find_pos / interp / extrap / levels kernels."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from aether_kernel_parts.common import _writable_1d, _nworkers


def _as_ij_lev2d(np: PythonObject, arr_obj: PythonObject) raises -> PythonObject:
    var arr = np.ascontiguousarray(arr_obj, dtype=np.float64)
    var ndim = Int(py=arr.ndim)
    if ndim == 1:
        arr = arr.reshape(Python.tuple(1, Int(py=arr.shape[0])))
    elif ndim != 2:
        raise Error("vertical arrays must be 1-D or 2-D (n_ij, n_lev)")
    return arr


def _vert_broadcast_rows(
    np: PythonObject, arr: PythonObject, n_ij: Int
) raises -> PythonObject:
    """Broadcast a ``(1, n_lev)`` column profile to ``(n_ij, n_lev)`` rows."""
    if Int(py=arr.shape[0]) == 1 and n_ij > 1:
        # Must be a fresh C-contiguous buffer — a plain ``broadcast_to(...).copy()``
        # through the PythonObject bridge can yield a flat span that does not
        # match row-major ``(n_ij, n_lev)`` for ``from_numpy_array``.
        var expanded = np.empty(Python.tuple(n_ij, Int(py=arr.shape[1])), dtype=arr.dtype)
        expanded[:] = arr
        return np.ascontiguousarray(expanded)
    if Int(py=arr.shape[0]) != n_ij:
        raise Error("vertical n_ij mismatch")
    return arr


def _vert_flat_f64(np: PythonObject, arr: PythonObject) raises -> PythonObject:
    """1-D C-contiguous writable float64 view (required by from_numpy_array)."""
    return _writable_1d(np, arr, np.float64)


def _vert_flat_i64(np: PythonObject, arr: PythonObject) raises -> PythonObject:
    return _writable_1d(np, arr, np.int64)


def _vert_flat_u8(np: PythonObject, arr: PythonObject) raises -> PythonObject:
    return _writable_1d(np, arr, np.uint8)


def find_pos_weights(
    v_src_obj: PythonObject,
    v_dst_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Interp1D_FindPos → 0-based int64 (n_ij, n_dst)."""
    var np = Python.import_module("numpy")
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 2:
        raise Error("FindPos requires n_src >= 2")

    var v_src_flat = _vert_flat_f64(np, v_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn = np.empty(Python.tuple(n_ij, n_dst), dtype=np.int64)
    var posn_flat = _vert_flat_i64(np, posn)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var v_src_p = v_src_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()

    var ascending = v_src_p[unsafe_offset=1] > v_src_p[unsafe_offset=0]
    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var uncertainty = 0.5 * Float64(n_src - 1)
                var index_real_s = 0.5 * Float64(n_src + 1)
                while uncertainty > 0.95:
                    uncertainty = 0.5 * uncertainty
                    var index_int = Int(index_real_s)
                    var j = index_int - 1
                    var dest = v_dst_p[unsafe_offset = base_dst + t]
                    var v_j = v_src_p[unsafe_offset = base_src + j]
                    var v_jp1 = v_src_p[unsafe_offset = base_src + j + 1]
                    if ascending:
                        if dest >= v_j:
                            index_real_s = index_real_s + uncertainty
                        if dest <= v_jp1:
                            index_real_s = index_real_s - uncertainty
                    else:
                        if dest >= v_j:
                            index_real_s = index_real_s - uncertainty
                        if dest <= v_jp1:
                            index_real_s = index_real_s + uncertainty
                posn_p[unsafe_offset = base_dst + t] = Int64(Int(index_real_s) - 1)
                t += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = len(v_src_s) + len(v_dst_s) + len(posn_s)
    if guard < 0:
        raise Error("find_pos_weights: impossible span length")
    return posn


def interp_linear_column(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Interp1D_Linear with clamped extrapolation (enables false)."""
    var np = Python.import_module("numpy")
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var state_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_src_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 2:
        raise Error("Interp1D_Linear requires n_src >= 2")

    var posn = np.ascontiguousarray(posn_obj, dtype=np.int64)
    if Int(py=posn.shape[0]) != n_ij or Int(py=posn.shape[1]) != n_dst:
        raise Error("posn shape mismatch")

    var ascending = Float64(py=v_src[0, 0]) < Float64(py=v_src[0, 1])
    var smallest = 0
    var largest = n_src - 1
    if not ascending:
        smallest = n_src - 1
        largest = 0

    var v_src_flat = _vert_flat_f64(np, v_src)
    var state_flat = _vert_flat_f64(np, state_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var out = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var out_flat = _vert_flat_f64(np, out)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)

    var v_src_p = v_src_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var p = Int(posn_p[unsafe_offset = base_dst + t])
                var lev1 = v_src_p[unsafe_offset = base_src + p]
                var s1 = state_p[unsafe_offset = base_src + p]
                var lev2 = v_src_p[unsafe_offset = base_src + p + 1]
                var s2 = state_p[unsafe_offset = base_src + p + 1]
                var slope = (s2 - s1) / (lev2 - lev1)
                var dest = v_dst_p[unsafe_offset = base_dst + t]
                var val = slope * (dest - lev1) + s1
                var v_lo = v_src_p[unsafe_offset = base_src + smallest]
                var v_hi = v_src_p[unsafe_offset = base_src + largest]
                if dest < v_lo:
                    val = state_p[unsafe_offset = base_src + smallest]
                elif dest > v_hi:
                    val = state_p[unsafe_offset = base_src + largest]
                out_p[unsafe_offset = base_dst + t] = val
                t += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = len(v_src_s) + len(state_s) + len(v_dst_s) + len(posn_s) + len(out_s)
    if guard < 0:
        raise Error("interp_linear_column: impossible span length")
    return out


def interp_linear_uniform(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Linear Interp1D for a column-uniform vertical axis.

    ``v_src`` / ``v_dst`` / ``posn`` are shared 1-D profiles (levels identical
    across all columns, e.g. LVL_PRES lnP). ``state`` is ``(n_ij, n_src)``.
    Per-dest coefficients are precomputed once; the parallel loop only reads
    ``state`` (contiguous), so there is no ``n_ij x n_src`` level broadcast.
    """
    var np = Python.import_module("numpy")
    var v_src = np.ascontiguousarray(np.asarray(v_src_obj).reshape(-1), dtype=np.float64)
    var v_dst = np.ascontiguousarray(np.asarray(v_dst_obj).reshape(-1), dtype=np.float64)
    var posn = np.ascontiguousarray(np.asarray(posn_obj).reshape(-1), dtype=np.int64)
    var state = np.ascontiguousarray(state_src_obj, dtype=np.float64)
    if Int(py=state.ndim) != 2:
        raise Error("interp_linear_uniform: state must be 2-D (n_ij, n_src)")
    var n_ij = Int(py=state.shape[0])
    var n_src = Int(py=state.shape[1])
    var n_dst = Int(py=v_dst.shape[0])
    if n_src < 2:
        raise Error("Interp1D_Linear requires n_src >= 2")
    if Int(py=v_src.shape[0]) != n_src:
        raise Error("interp_linear_uniform: v_src length != n_src")
    if Int(py=posn.shape[0]) != n_dst:
        raise Error("interp_linear_uniform: posn length != n_dst")

    var v_src_flat = _vert_flat_f64(np, v_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var state_flat = _vert_flat_f64(np, state)
    var out = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var out_flat = _vert_flat_f64(np, out)

    # Per-dest precomputed coefficients (shared across columns).
    var fac_np = np.empty(n_dst, dtype=np.float64)
    var lo_np = np.empty(n_dst, dtype=np.int64)  # lower src index p
    var mode_np = np.empty(n_dst, dtype=np.int64)  # 0 interp, 1 clamp-lo, 2 clamp-hi
    var fac_w = _vert_flat_f64(np, fac_np)
    var lo_w = _vert_flat_i64(np, lo_np)
    var mode_w = _vert_flat_i64(np, mode_np)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)
    var fac_s = from_numpy_array[DType.float64](fac_w)
    var lo_s = from_numpy_array[DType.int64](lo_w)
    var mode_s = from_numpy_array[DType.int64](mode_w)

    var v_src_p = v_src_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()
    var fac_p = fac_s.unsafe_ptr()
    var lo_p = lo_s.unsafe_ptr()
    var mode_p = mode_s.unsafe_ptr()

    var ascending = v_src_p[unsafe_offset=0] < v_src_p[unsafe_offset=1]
    var smallest = 0
    var largest = n_src - 1
    if not ascending:
        smallest = n_src - 1
        largest = 0
    var v_lo = v_src_p[unsafe_offset=smallest]
    var v_hi = v_src_p[unsafe_offset=largest]

    var t = 0
    while t < n_dst:
        var dest = v_dst_p[unsafe_offset=t]
        if dest < v_lo:
            mode_p[unsafe_offset=t] = 1
            lo_p[unsafe_offset=t] = Int64(smallest)
            fac_p[unsafe_offset=t] = 0.0
        elif dest > v_hi:
            mode_p[unsafe_offset=t] = 2
            lo_p[unsafe_offset=t] = Int64(largest)
            fac_p[unsafe_offset=t] = 0.0
        else:
            var p = Int(posn_p[unsafe_offset=t])
            var lev1 = v_src_p[unsafe_offset=p]
            var lev2 = v_src_p[unsafe_offset = p + 1]
            mode_p[unsafe_offset=t] = 0
            lo_p[unsafe_offset=t] = Int64(p)
            fac_p[unsafe_offset=t] = (dest - lev1) / (lev2 - lev1)
        t += 1

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var tt = 0
            while tt < n_dst:
                # mode/lo/fac are per-dest (length n_dst), shared across columns.
                var md = mode_p[unsafe_offset=tt]
                var idx = Int(lo_p[unsafe_offset=tt])
                var val: Float64
                if md == 0:
                    var f = fac_p[unsafe_offset=tt]
                    var s1 = state_p[unsafe_offset = base_src + idx]
                    var s2 = state_p[unsafe_offset = base_src + idx + 1]
                    val = s1 + f * (s2 - s1)
                else:
                    val = state_p[unsafe_offset = base_src + idx]
                out_p[unsafe_offset = base_dst + tt] = val
                tt += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = (
        len(v_src_s) + len(v_dst_s) + len(posn_s) + len(state_s) + len(out_s)
        + len(fac_s) + len(lo_s) + len(mode_s)
    )
    if guard < 0:
        raise Error("interp_linear_uniform: impossible span length")
    return out


def interp_linear_uniform_zyx(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Linear Interp1D for column-uniform levels on planar ``(N, Z, Y, X)``.

    Avoids the ``(N·Y·X, Z)`` transpose + dtype upcast that dominate wall time
    after horizontal remapping. ``state`` is C-contiguous float32 or float64
    with shape ``(n_src, ny, nx)`` or ``(n_leading, n_src, ny, nx)``. Output
    keeps the same dtype/layout with ``n_src`` replaced by ``n_dst``.
    """
    var np = Python.import_module("numpy")
    var v_src = np.ascontiguousarray(np.asarray(v_src_obj).reshape(-1), dtype=np.float64)
    var v_dst = np.ascontiguousarray(np.asarray(v_dst_obj).reshape(-1), dtype=np.float64)
    var posn = np.ascontiguousarray(np.asarray(posn_obj).reshape(-1), dtype=np.int64)
    var state_in = np.asarray(state_src_obj)
    var is_f32 = state_in.dtype == np.float32
    var state: PythonObject
    if is_f32:
        state = np.ascontiguousarray(state_in, dtype=np.float32)
    else:
        state = np.ascontiguousarray(state_in, dtype=np.float64)

    var ndim = Int(py=state.ndim)
    var n_leading: Int
    var n_src: Int
    var ny: Int
    var nx: Int
    if ndim == 3:
        n_leading = 1
        n_src = Int(py=state.shape[0])
        ny = Int(py=state.shape[1])
        nx = Int(py=state.shape[2])
    elif ndim == 4:
        n_leading = Int(py=state.shape[0])
        n_src = Int(py=state.shape[1])
        ny = Int(py=state.shape[2])
        nx = Int(py=state.shape[3])
    else:
        raise Error("interp_linear_uniform_zyx: state must be 3-D or 4-D")

    var n_dst = Int(py=v_dst.shape[0])
    var n_plane = ny * nx
    var n_ij = n_leading * n_plane
    if n_src < 2:
        raise Error("Interp1D_Linear requires n_src >= 2")
    if Int(py=v_src.shape[0]) != n_src:
        raise Error("interp_linear_uniform_zyx: v_src length != n_src")
    if Int(py=posn.shape[0]) != n_dst:
        raise Error("interp_linear_uniform_zyx: posn length != n_dst")
    if n_plane < 1 or n_leading < 1:
        raise Error("interp_linear_uniform_zyx: empty spatial/leading dims")

    # Shared per-dest coefficients (float64 math on lnP).
    var fac_np = np.empty(n_dst, dtype=np.float64)
    var lo_np = np.empty(n_dst, dtype=np.int64)
    var mode_np = np.empty(n_dst, dtype=np.int64)
    var v_src_flat = _vert_flat_f64(np, v_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var fac_w = _vert_flat_f64(np, fac_np)
    var lo_w = _vert_flat_i64(np, lo_np)
    var mode_w = _vert_flat_i64(np, mode_np)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var fac_s = from_numpy_array[DType.float64](fac_w)
    var lo_s = from_numpy_array[DType.int64](lo_w)
    var mode_s = from_numpy_array[DType.int64](mode_w)
    var v_src_p = v_src_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var fac_p = fac_s.unsafe_ptr()
    var lo_p = lo_s.unsafe_ptr()
    var mode_p = mode_s.unsafe_ptr()

    var ascending = v_src_p[unsafe_offset=0] < v_src_p[unsafe_offset=1]
    var smallest = 0
    var largest = n_src - 1
    if not ascending:
        smallest = n_src - 1
        largest = 0
    var v_lo = v_src_p[unsafe_offset=smallest]
    var v_hi = v_src_p[unsafe_offset=largest]

    var t = 0
    while t < n_dst:
        var dest = v_dst_p[unsafe_offset=t]
        if dest < v_lo:
            mode_p[unsafe_offset=t] = 1
            lo_p[unsafe_offset=t] = Int64(smallest)
            fac_p[unsafe_offset=t] = 0.0
        elif dest > v_hi:
            mode_p[unsafe_offset=t] = 2
            lo_p[unsafe_offset=t] = Int64(largest)
            fac_p[unsafe_offset=t] = 0.0
        else:
            var p = Int(posn_p[unsafe_offset=t])
            var lev1 = v_src_p[unsafe_offset=p]
            var lev2 = v_src_p[unsafe_offset = p + 1]
            mode_p[unsafe_offset=t] = 0
            lo_p[unsafe_offset=t] = Int64(p)
            fac_p[unsafe_offset=t] = (dest - lev1) / (lev2 - lev1)
        t += 1

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    var out: PythonObject
    if is_f32:
        if ndim == 3:
            out = np.empty(Python.tuple(n_dst, ny, nx), dtype=np.float32)
        else:
            out = np.empty(Python.tuple(n_leading, n_dst, ny, nx), dtype=np.float32)
        var state_flat = _writable_1d(np, state, np.float32)
        var out_flat = _writable_1d(np, out, np.float32)
        var state_s = from_numpy_array[DType.float32](state_flat)
        var out_s = from_numpy_array[DType.float32](out_flat)
        var state_p = state_s.unsafe_ptr()
        var out_p = out_s.unsafe_ptr()

        def work_f32(w: Int) {var}:
            var i0 = w * chunk
            var i1 = i0 + chunk
            if i1 > n_ij:
                i1 = n_ij
            var i = i0
            while i < i1:
                var lead = i // n_plane
                var xy = i - lead * n_plane
                var src_base = lead * n_src * n_plane + xy
                var dst_base = lead * n_dst * n_plane + xy
                var tt = 0
                while tt < n_dst:
                    var md = mode_p[unsafe_offset=tt]
                    var idx = Int(lo_p[unsafe_offset=tt])
                    var val: Float32
                    if md == 0:
                        var f = Float32(fac_p[unsafe_offset=tt])
                        var s1 = state_p[unsafe_offset = src_base + idx * n_plane]
                        var s2 = state_p[unsafe_offset = src_base + (idx + 1) * n_plane]
                        val = s1 + f * (s2 - s1)
                    else:
                        val = state_p[unsafe_offset = src_base + idx * n_plane]
                    out_p[unsafe_offset = dst_base + tt * n_plane] = val
                    tt += 1
                i += 1

        if n_ij > 4096 and workers > 1:
            var _pi_work_f32 = 0
            while _pi_work_f32 < workers:
                work_f32(_pi_work_f32)
                _pi_work_f32 += 1
        else:
            var w = 0
            while w < workers:
                work_f32(w)
                w += 1
        var guard32 = (
            len(v_src_s) + len(v_dst_s) + len(posn_s) + len(state_s) + len(out_s)
            + len(fac_s) + len(lo_s) + len(mode_s)
        )
        if guard32 < 0:
            raise Error("interp_linear_uniform_zyx f32: impossible span")
        return out

    if ndim == 3:
        out = np.empty(Python.tuple(n_dst, ny, nx), dtype=np.float64)
    else:
        out = np.empty(Python.tuple(n_leading, n_dst, ny, nx), dtype=np.float64)
    var state_flat64 = _writable_1d(np, state, np.float64)
    var out_flat64 = _writable_1d(np, out, np.float64)
    var state_s64 = from_numpy_array[DType.float64](state_flat64)
    var out_s64 = from_numpy_array[DType.float64](out_flat64)
    var state_p64 = state_s64.unsafe_ptr()
    var out_p64 = out_s64.unsafe_ptr()

    def work_f64(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var lead = i // n_plane
            var xy = i - lead * n_plane
            var src_base = lead * n_src * n_plane + xy
            var dst_base = lead * n_dst * n_plane + xy
            var tt = 0
            while tt < n_dst:
                var md = mode_p[unsafe_offset=tt]
                var idx = Int(lo_p[unsafe_offset=tt])
                var val: Float64
                if md == 0:
                    var f = fac_p[unsafe_offset=tt]
                    var s1 = state_p64[unsafe_offset = src_base + idx * n_plane]
                    var s2 = state_p64[unsafe_offset = src_base + (idx + 1) * n_plane]
                    val = s1 + f * (s2 - s1)
                else:
                    val = state_p64[unsafe_offset = src_base + idx * n_plane]
                out_p64[unsafe_offset = dst_base + tt * n_plane] = val
                tt += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_f64 = 0
        while _pi_work_f64 < workers:
            work_f64(_pi_work_f64)
            _pi_work_f64 += 1
    else:
        var w2 = 0
        while w2 < workers:
            work_f64(w2)
            w2 += 1
    var guard64 = (
        len(v_src_s) + len(v_dst_s) + len(posn_s) + len(state_s64) + len(out_s64)
        + len(fac_s) + len(lo_s) + len(mode_s)
    )
    if guard64 < 0:
        raise Error("interp_linear_uniform_zyx f64: impossible span")
    return out


def interp_nearest_column(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Interp1D_NearestNeighbour."""
    var np = Python.import_module("numpy")
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var state_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_src_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 2:
        raise Error("Interp1D_NearestNeighbour requires n_src >= 2")
    var posn = np.ascontiguousarray(posn_obj, dtype=np.int64)

    var v_src_flat = _vert_flat_f64(np, v_src)
    var state_flat = _vert_flat_f64(np, state_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var out = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var out_flat = _vert_flat_f64(np, out)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)

    var v_src_p = v_src_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var p = Int(posn_p[unsafe_offset = base_dst + t])
                # i2_nearest_tie: float64 strict <, tie keeps the upper sample.
                var lev_b = v_src_p[unsafe_offset = base_src + p]
                var lev_a = v_src_p[unsafe_offset = base_src + p + 1]
                var dest = v_dst_p[unsafe_offset = base_dst + t]
                var db = dest - lev_b
                if db < 0.0:
                    db = -db
                var da = dest - lev_a
                if da < 0.0:
                    da = -da
                if db < da:
                    out_p[unsafe_offset = base_dst + t] = state_p[
                        unsafe_offset = base_src + p
                    ]
                else:
                    out_p[unsafe_offset = base_dst + t] = state_p[
                        unsafe_offset = base_src + p + 1
                    ]
                t += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = len(v_src_s) + len(state_s) + len(v_dst_s) + len(posn_s) + len(out_s)
    if guard < 0:
        raise Error("interp_nearest_column: impossible span length")
    return out


def interp_cubic_lagrange_column(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Interp1D_CubicLagrange with clamped extrapolation."""
    var np = Python.import_module("numpy")
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var state_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_src_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 4:
        raise Error("Interp1D_CubicLagrange requires n_src >= 4")
    var posn = np.ascontiguousarray(posn_obj, dtype=np.int64)
    var ascending = Float64(py=v_src[0, 0]) < Float64(py=v_src[0, 1])
    var smallest = 0
    var largest = n_src - 1
    if not ascending:
        smallest = n_src - 1
        largest = 0

    var v_src_flat = _vert_flat_f64(np, v_src)
    var state_flat = _vert_flat_f64(np, state_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var out = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var out_flat = _vert_flat_f64(np, out)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)

    var v_src_p = v_src_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var p = Int(posn_p[unsafe_offset = base_dst + t])
                # 0-based: first = max(min(posn, N-4), 0)
                var first = p
                if first > n_src - 4:
                    first = n_src - 4
                if first < 0:
                    first = 0
                var x1 = v_src_p[unsafe_offset = base_src + first]
                var x2 = v_src_p[unsafe_offset = base_src + first + 1]
                var x3 = v_src_p[unsafe_offset = base_src + first + 2]
                var x4 = v_src_p[unsafe_offset = base_src + first + 3]
                var z1 = state_p[unsafe_offset = base_src + first]
                var z2 = state_p[unsafe_offset = base_src + first + 1]
                var z3 = state_p[unsafe_offset = base_src + first + 2]
                var z4 = state_p[unsafe_offset = base_src + first + 3]
                var cx1 = 1.0 / (x2 - x1)
                var cx2 = 1.0 / (x3 - x1)
                var cx3 = 1.0 / (x3 - x2)
                var cx4 = 1.0 / (x4 - x1)
                var cx5 = 1.0 / (x4 - x2)
                var cx6 = 1.0 / (x4 - x3)
                var a1 = z1
                var a2 = cx1 * (z2 - z1)
                var a3 = cx2 * (cx3 * (z3 - z2) - cx1 * (z2 - z1))
                var a4 = cx4 * (
                    cx5 * (cx6 * (z4 - z3) - cx3 * (z3 - z2))
                    - cx2 * (cx3 * (z3 - z2) - cx1 * (z2 - z1))
                )
                var xt = v_dst_p[unsafe_offset = base_dst + t]
                var val = a1 + (xt - x1) * (a2 + (xt - x2) * (a3 + a4 * (xt - x3)))
                var v_lo = v_src_p[unsafe_offset = base_src + smallest]
                var v_hi = v_src_p[unsafe_offset = base_src + largest]
                if xt < v_lo:
                    val = state_p[unsafe_offset = base_src + smallest]
                elif xt > v_hi:
                    val = state_p[unsafe_offset = base_src + largest]
                out_p[unsafe_offset = base_dst + t] = val
                t += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = len(v_src_s) + len(state_s) + len(v_dst_s) + len(posn_s) + len(out_s)
    if guard < 0:
        raise Error("interp_cubic_lagrange_column: impossible span length")
    return out


def interp_cubic_with_derivs_column(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    state_deriv_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Interp1D_CubicWithDerivs; returns dict state/deriv."""
    var np = Python.import_module("numpy")
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var state_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_src_obj), n_ij)
    var state_deriv = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_deriv_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 2:
        raise Error("Interp1D_CubicWithDerivs requires n_src >= 2")
    var posn = np.ascontiguousarray(posn_obj, dtype=np.int64)
    var ascending = Float64(py=v_src[0, 0]) < Float64(py=v_src[0, 1])
    var smallest = 0
    var largest = n_src - 1
    if not ascending:
        smallest = n_src - 1
        largest = 0

    var v_src_flat = _vert_flat_f64(np, v_src)
    var state_flat = _vert_flat_f64(np, state_src)
    var deriv_flat = _vert_flat_f64(np, state_deriv)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var out = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var dout = np.empty(Python.tuple(n_ij, n_dst), dtype=np.float64)
    var out_flat = _vert_flat_f64(np, out)
    var dout_flat = _vert_flat_f64(np, dout)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var deriv_s = from_numpy_array[DType.float64](deriv_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)
    var dout_s = from_numpy_array[DType.float64](dout_flat)

    var v_src_p = v_src_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var deriv_p = deriv_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()
    var dout_p = dout_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var p = Int(posn_p[unsafe_offset = base_dst + t])
                var level_below = v_src_p[unsafe_offset = base_src + p]
                var level_above = v_src_p[unsafe_offset = base_src + p + 1]
                var level_centre = 0.5 * (level_below + level_above)
                var sb0 = state_p[unsafe_offset = base_src + p]
                var sa0 = state_p[unsafe_offset = base_src + p + 1]
                var sb1 = deriv_p[unsafe_offset = base_src + p]
                var sa1 = deriv_p[unsafe_offset = base_src + p + 1]
                var delta_l_in2 = level_above - level_below
                var over2 = 1.0 / delta_l_in2
                var dest = v_dst_p[unsafe_offset = base_dst + t]
                var delta_l_tar = dest - level_centre
                var diff_delta = (
                    0.125 * delta_l_in2 * delta_l_in2
                    - 0.5 * delta_l_tar * delta_l_tar
                )
                var sc0 = 0.5 * (sa0 + sb0)
                var sc1 = (sa0 - sb0) * over2
                var sc2 = (sa1 - sb1) * over2
                var sc3 = ((sa1 - sc1) - (sc1 - sb1)) * over2 * over2
                var st2 = sc2 + 2.0 * delta_l_tar * sc3
                var st1 = sc1 + delta_l_tar * st2
                var st0 = sc0 + delta_l_tar * sc1
                var val = st0 - diff_delta * st2
                var dval = st1 - 2.0 * diff_delta * sc3
                var v_lo = v_src_p[unsafe_offset = base_src + smallest]
                var v_hi = v_src_p[unsafe_offset = base_src + largest]
                if dest < v_lo:
                    val = state_p[unsafe_offset = base_src + smallest]
                    dval = deriv_p[unsafe_offset = base_src + smallest]
                elif dest > v_hi:
                    val = state_p[unsafe_offset = base_src + largest]
                    dval = deriv_p[unsafe_offset = base_src + largest]
                out_p[unsafe_offset = base_dst + t] = val
                dout_p[unsafe_offset = base_dst + t] = dval
                t += 1
            i += 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var guard = (
        len(v_src_s) + len(state_s) + len(deriv_s) + len(v_dst_s)
        + len(posn_s) + len(out_s) + len(dout_s)
    )
    if guard < 0:
        raise Error("interp_cubic_with_derivs_column: impossible span length")

    var result = Python.dict()
    result["state"] = out
    result["deriv"] = dout
    return result


def apply_extrap_column(
    v_src_obj: PythonObject,
    state_src_obj: PythonObject,
    v_dst_obj: PythonObject,
    posn_obj: PythonObject,
    state_dst_obj: PythonObject,
    mode_obj: PythonObject,
    guide_down_obj: PythonObject,
    guide_up_obj: PythonObject,
) raises -> PythonObject:
    """Librmn Extrap1D post-pass. Returns dict state/abort."""
    var np = Python.import_module("numpy")
    var mode = String(mode_obj).lower()
    var v_dst = _as_ij_lev2d(np, v_dst_obj)
    var n_ij = Int(py=v_dst.shape[0])
    var n_dst = Int(py=v_dst.shape[1])
    var v_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, v_src_obj), n_ij)
    var state_src = _vert_broadcast_rows(np, _as_ij_lev2d(np, state_src_obj), n_ij)
    var n_src = Int(py=v_src.shape[1])
    if n_src < 2:
        raise Error("Extrap1D requires n_src >= 2")
    var posn = np.ascontiguousarray(posn_obj, dtype=np.int64)
    var out = np.ascontiguousarray(state_dst_obj, dtype=np.float64).copy()
    if mode == "clamped":
        var clamped = Python.dict()
        clamped["state"] = out
        clamped["abort"] = False
        return clamped

    # mode_code: 1=abort, 2=lapserate, 3=fixed (0 = unrecognized, no-op).
    var mode_code = 0
    if mode == "abort":
        mode_code = 1
    elif mode == "lapserate":
        mode_code = 2
    elif mode == "fixed":
        mode_code = 3

    var ascending = Float64(py=v_src[0, 1]) > Float64(py=v_src[0, 0])
    var idx_lo = 0
    var idx_hi = n_src - 1
    var pos_lo = 0
    var pos_hi = n_src - 2
    if not ascending:
        idx_lo = n_src - 1
        idx_hi = 0
        pos_lo = n_src - 2
        pos_hi = 0

    var guide_down = Float64(py=guide_down_obj)
    var guide_up = Float64(py=guide_up_obj)

    var v_src_flat = _vert_flat_f64(np, v_src)
    var state_flat = _vert_flat_f64(np, state_src)
    var v_dst_flat = _vert_flat_f64(np, v_dst)
    var posn_flat = _vert_flat_i64(np, posn)
    var out_flat = _vert_flat_f64(np, out)

    var v_src_s = from_numpy_array[DType.float64](v_src_flat)
    var state_s = from_numpy_array[DType.float64](state_flat)
    var v_dst_s = from_numpy_array[DType.float64](v_dst_flat)
    var posn_s = from_numpy_array[DType.int64](posn_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)

    var v_src_p = v_src_s.unsafe_ptr()
    var state_p = state_s.unsafe_ptr()
    var v_dst_p = v_dst_s.unsafe_ptr()
    var posn_p = posn_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    # One uint8 abort flag per worker slot — each worker writes only its own
    # slot, so this is race-free under parallelize without needing a lock.
    var abort_flags = np.zeros(workers, dtype=np.uint8)
    var abort_flat = _vert_flat_u8(np, abort_flags)
    var abort_s = from_numpy_array[DType.uint8](abort_flat)
    var abort_p = abort_s.unsafe_ptr()

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n_ij:
            i1 = n_ij
        var local_abort: UInt8 = 0
        var i = i0
        while i < i1:
            var base_src = i * n_src
            var base_dst = i * n_dst
            var t = 0
            while t < n_dst:
                var p = Int(posn_p[unsafe_offset = base_dst + t])
                var dest = v_dst_p[unsafe_offset = base_dst + t]
                if p == pos_lo and dest < v_src_p[unsafe_offset = base_src + idx_lo]:
                    var v_edge = v_src_p[unsafe_offset = base_src + idx_lo]
                    if mode_code == 1:
                        local_abort = 1
                    elif mode_code == 2:
                        out_p[unsafe_offset = base_dst + t] = state_p[
                            unsafe_offset = base_src + idx_lo
                        ] + guide_down * (dest - v_edge)
                    elif mode_code == 3:
                        out_p[unsafe_offset = base_dst + t] = guide_down
                elif p == pos_hi and dest > v_src_p[unsafe_offset = base_src + idx_hi]:
                    var v_edge_hi = v_src_p[unsafe_offset = base_src + idx_hi]
                    if mode_code == 1:
                        local_abort = 1
                    elif mode_code == 2:
                        out_p[unsafe_offset = base_dst + t] = state_p[
                            unsafe_offset = base_src + idx_hi
                        ] + guide_up * (dest - v_edge_hi)
                    elif mode_code == 3:
                        out_p[unsafe_offset = base_dst + t] = guide_up
                t += 1
            i += 1
        if local_abort != 0:
            abort_p[unsafe_offset=w] = 1

    if n_ij > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var did_abort = False
    var wi = 0
    while wi < workers:
        if abort_p[unsafe_offset=wi] != 0:
            did_abort = True
            break
        wi += 1

    var guard = (
        len(v_src_s) + len(state_s) + len(v_dst_s) + len(posn_s)
        + len(out_s) + len(abort_s)
    )
    if guard < 0:
        raise Error("apply_extrap_column: impossible span length")

    var result = Python.dict()
    result["state"] = out
    result["abort"] = did_abort
    return result


def levels_column(
    vcode_obj: PythonObject,
    a_obj: PythonObject,
    b_obj: PythonObject,
    p0_obj: PythonObject,
    force_mask_obj: PythonObject,
    n_ij_obj: PythonObject,
    opts_obj: PythonObject,
) raises -> PythonObject:
    """Vgrid M3/M3b level cubes → (n_ij, n_lev).

    opts = (pref, in_log, c, p0_ls). Kept ≤8 PythonObject args for def_function.
    """
    var np = Python.import_module("numpy")
    var vcode = Int(py=vcode_obj)
    var a = np.ascontiguousarray(a_obj, dtype=np.float64).reshape(-1)
    var n_lev = Int(py=a.shape[0])
    var n_ij = Int(py=n_ij_obj)
    if n_ij < 1:
        raise Error("n_ij must be >= 1")
    if n_lev < 1:
        raise Error("a must have at least one level")
    var pref_obj = opts_obj[0]
    var in_log = Bool(py=opts_obj[1])
    var c_obj = opts_obj[2]
    var p0_ls_obj = opts_obj[3]
    var out = np.empty(Python.tuple(n_ij, n_lev), dtype=np.float64)

    var a_flat = _vert_flat_f64(np, a)
    var out_flat = _vert_flat_f64(np, out)
    var a_s = from_numpy_array[DType.float64](a_flat)
    var out_s = from_numpy_array[DType.float64](out_flat)
    var a_p = a_s.unsafe_ptr()
    var out_p = out_s.unsafe_ptr()

    var workers = _nworkers(n_ij if n_ij > 1 else 1)
    var chunk = (n_ij + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    if vcode == 4001:
        if in_log:
            raise Error("vcode 4001 is height; in_log must be False")

        def work_4001(w: Int) {var}:
            var i0 = w * chunk
            var i1 = i0 + chunk
            if i1 > n_ij:
                i1 = n_ij
            var i = i0
            while i < i1:
                var base = i * n_lev
                var k = 0
                while k < n_lev:
                    out_p[unsafe_offset = base + k] = a_p[unsafe_offset=k]
                    k += 1
                i += 1

        if n_ij > 4096 and workers > 1:
            var _pi_work_4001 = 0
            while _pi_work_4001 < workers:
                work_4001(_pi_work_4001)
                _pi_work_4001 += 1
        else:
            var w_4001 = 0
            while w_4001 < workers:
                work_4001(w_4001)
                w_4001 += 1
        var guard_4001 = len(a_s) + len(out_s)
        if guard_4001 < 0:
            raise Error("levels_column: impossible span length")
        return out

    if vcode == 2001:
        # Sequential + np.log: V2 Cvgd bit-parity (std.math.log drifts past 1e-10).
        var k = 0
        while k < n_lev:
            var lvl = a_p[unsafe_offset=k]
            var val = lvl
            if in_log:
                val = Float64(py=np.log(lvl))
            var i = 0
            while i < n_ij:
                out_p[unsafe_offset = i * n_lev + k] = val
                i += 1
            k += 1
        var guard_2001 = len(a_s) + len(out_s)
        if guard_2001 < 0:
            raise Error("levels_column: impossible span length")
        return out

    var b = np.ascontiguousarray(b_obj, dtype=np.float64).reshape(-1)
    if Int(py=b.shape[0]) != n_lev:
        raise Error("a / b length mismatch")
    var b_flat = _vert_flat_f64(np, b)
    var b_s = from_numpy_array[DType.float64](b_flat)
    var b_p = b_s.unsafe_ptr()

    var p0 = np.ascontiguousarray(p0_obj, dtype=np.float64).reshape(-1)
    if Int(py=p0.shape[0]) == 1 and n_ij > 1:
        p0 = np.broadcast_to(p0, n_ij).copy()
    if Int(py=p0.shape[0]) != n_ij:
        raise Error("p0 length mismatch")
    var p0_flat = _vert_flat_f64(np, p0)
    var p0_s = from_numpy_array[DType.float64](p0_flat)
    var p0_p = p0_s.unsafe_ptr()

    if vcode == 1001 or vcode == 1002:
        var k1 = 0
        while k1 < n_lev:
            var i1 = 0
            while i1 < n_ij:
                var lvl1 = a_p[unsafe_offset=k1] + b_p[unsafe_offset=k1] * p0_p[
                    unsafe_offset=i1
                ]
                if in_log:
                    out_p[unsafe_offset = i1 * n_lev + k1] = Float64(py=np.log(lvl1))
                else:
                    out_p[unsafe_offset = i1 * n_lev + k1] = lvl1
                i1 += 1
            k1 += 1
        var guard_1001 = len(a_s) + len(b_s) + len(p0_s) + len(out_s)
        if guard_1001 < 0:
            raise Error("levels_column: impossible span length")
        return out

    var force = np.ascontiguousarray(force_mask_obj, dtype=np.uint8)
    if Int(py=force.shape[0]) != n_lev:
        raise Error("force_mask length must equal n_lev")
    var force_flat = _vert_flat_u8(np, force)
    var force_s = from_numpy_array[DType.uint8](force_flat)
    var force_p = force_s.unsafe_ptr()

    if vcode == 5005 or vcode == 5002:
        var pref = Float64(py=pref_obj)
        if pref <= 0.0:
            raise Error("pref > 0 required for hybrid pressure vcode")
        var k2 = 0
        while k2 < n_lev:
            var i2 = 0
            while i2 < n_ij:
                var s = Float64(py=np.log(p0_p[unsafe_offset=i2] / pref))
                var lvl2 = a_p[unsafe_offset=k2] + b_p[unsafe_offset=k2] * s
                if in_log:
                    out_p[unsafe_offset = i2 * n_lev + k2] = lvl2
                elif force_p[unsafe_offset=k2] != 0:
                    out_p[unsafe_offset = i2 * n_lev + k2] = p0_p[unsafe_offset=i2]
                else:
                    out_p[unsafe_offset = i2 * n_lev + k2] = Float64(py=np.exp(lvl2))
                i2 += 1
            k2 += 1
        var guard_5005 = (
            len(a_s) + len(b_s) + len(p0_s) + len(force_s) + len(out_s)
        )
        if guard_5005 < 0:
            raise Error("levels_column: impossible span length")
        return out

    var c = np.ascontiguousarray(c_obj, dtype=np.float64).reshape(-1)
    if Int(py=c.shape[0]) != n_lev:
        raise Error("a / b / c length mismatch")
    var c_flat = _vert_flat_f64(np, c)
    var c_s = from_numpy_array[DType.float64](c_flat)
    var c_p = c_s.unsafe_ptr()

    if vcode == 5100:
        var pref5 = Float64(py=pref_obj)
        if pref5 <= 0.0:
            raise Error("pref > 0 required for vcode 5100")
        var p0ls = np.ascontiguousarray(p0_ls_obj, dtype=np.float64).reshape(-1)
        if Int(py=p0ls.shape[0]) == 1 and n_ij > 1:
            p0ls = np.broadcast_to(p0ls, n_ij).copy()
        if Int(py=p0ls.shape[0]) != n_ij:
            raise Error("p0_ls length mismatch")
        var p0ls_flat = _vert_flat_f64(np, p0ls)
        var p0ls_s = from_numpy_array[DType.float64](p0ls_flat)
        var p0ls_p = p0ls_s.unsafe_ptr()
        var k3 = 0
        while k3 < n_lev:
            var i3 = 0
            while i3 < n_ij:
                var s3 = Float64(py=np.log(p0_p[unsafe_offset=i3] / pref5))
                var sl3 = Float64(py=np.log(p0ls_p[unsafe_offset=i3] / pref5))
                var lvl3 = (
                    a_p[unsafe_offset=k3]
                    + b_p[unsafe_offset=k3] * s3
                    + c_p[unsafe_offset=k3] * sl3
                )
                if in_log:
                    out_p[unsafe_offset = i3 * n_lev + k3] = lvl3
                elif force_p[unsafe_offset=k3] != 0:
                    out_p[unsafe_offset = i3 * n_lev + k3] = p0_p[unsafe_offset=i3]
                else:
                    out_p[unsafe_offset = i3 * n_lev + k3] = Float64(py=np.exp(lvl3))
                i3 += 1
            k3 += 1
        var guard_5100 = (
            len(a_s) + len(b_s) + len(c_s) + len(p0_s) + len(p0ls_s)
            + len(force_s) + len(out_s)
        )
        if guard_5100 < 0:
            raise Error("levels_column: impossible span length")
        return out

    if vcode == 21001 or vcode == 21002:
        if in_log:
            raise Error("height vcode; in_log must be False")
        var p0ls2 = np.ascontiguousarray(p0_ls_obj, dtype=np.float64).reshape(-1)
        if Int(py=p0ls2.shape[0]) == 1 and n_ij > 1:
            p0ls2 = np.broadcast_to(p0ls2, n_ij).copy()
        if Int(py=p0ls2.shape[0]) != n_ij:
            p0ls2 = p0
        var p0ls2_flat = _vert_flat_f64(np, p0ls2)
        var p0ls2_s = from_numpy_array[DType.float64](p0ls2_flat)
        var p0ls2_p = p0ls2_s.unsafe_ptr()

        def work_21001(w: Int) {var}:
            var i0 = w * chunk
            var i1 = i0 + chunk
            if i1 > n_ij:
                i1 = n_ij
            var i = i0
            while i < i1:
                var base = i * n_lev
                var p0i = p0_p[unsafe_offset=i]
                var p0lsi = p0ls2_p[unsafe_offset=i]
                var k = 0
                while k < n_lev:
                    if force_p[unsafe_offset=k] != 0:
                        out_p[unsafe_offset = base + k] = p0i
                    else:
                        out_p[unsafe_offset = base + k] = (
                            a_p[unsafe_offset=k]
                            + b_p[unsafe_offset=k] * p0i
                            + c_p[unsafe_offset=k] * p0lsi
                        )
                    k += 1
                i += 1

        if n_ij > 4096 and workers > 1:
            var _pi_work_21001 = 0
            while _pi_work_21001 < workers:
                work_21001(_pi_work_21001)
                _pi_work_21001 += 1
        else:
            var w_21001 = 0
            while w_21001 < workers:
                work_21001(w_21001)
                w_21001 += 1
        var guard_21001 = (
            len(a_s) + len(b_s) + len(c_s) + len(p0_s) + len(p0ls2_s)
            + len(force_s) + len(out_s)
        )
        if guard_21001 < 0:
            raise Error("levels_column: impossible span length")
        return out

    raise Error("unsupported vertical vcode")
