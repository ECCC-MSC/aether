"""Stencil weight builders (nearest / bilinear / cubic)."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from aether_kernel_parts.common import (
    _writable_1d,
    _floor_int,
    _imod,
    _rpn_cubic_w0,
    _rpn_cubic_w1,
    _rpn_cubic_w2,
    _rpn_cubic_w3,
    _nworkers,
    _append_bilin,
    _emit_bilin_ptr,
    _bilin_inside,
    _clip_nearest_ij,
    _half_cell_in,
)


def build_stencil_weights_fast(
    fx_obj: PythonObject,
    fy_obj: PythonObject,
    nx_obj: PythonObject,
    ny_obj: PythonObject,
    method_obj: PythonObject,
    extrap_obj: PythonObject,
    periodic_lon_obj: PythonObject,
    lon_period_obj: PythonObject,
) raises -> PythonObject:
    """Stencil COO written into fixed per-dest slots, then compacted.

    Parallel over destinations using offsets ``d * per_dst`` (nearest=1,
    bilinear=4, cubic=16). Empty slots stay weight=0 and are dropped on compact.
    ``lon_period`` is the X wrap modulus when periodic (``nx`` or ``nx-1``
    for repeated-seam axes).
    """
    var np = Python.import_module("numpy")
    var fx = _writable_1d(np, fx_obj, np.float64)
    var fy = _writable_1d(np, fy_obj, np.float64)
    var n = Int(py=fx.shape[0])
    var nx = Int(py=nx_obj)
    var ny = Int(py=ny_obj)
    var method = String(py=method_obj)
    var extrap = String(py=extrap_obj)
    var periodic = Bool(py=periodic_lon_obj)
    var period = Int(py=lon_period_obj)
    if period < 1:
        period = nx

    var use_cubic = method == "cubic" and nx >= 4 and ny >= 4
    var use_nearest = method == "nearest" or method == "subnearest"

    var per_dst = 4
    if use_nearest:
        per_dst = 1
    elif use_cubic:
        per_dst = 16
    var cap = n * per_dst

    var row = np.zeros(cap, dtype=np.int64)
    var col = np.zeros(cap, dtype=np.int64)
    var weight = np.zeros(cap, dtype=np.float64)
    var abort_flags = np.zeros(n, dtype=np.uint8)

    var fx_s = from_numpy_array[DType.float64](fx)
    var fy_s = from_numpy_array[DType.float64](fy)
    var row_s = from_numpy_array[DType.int64](row)
    var col_s = from_numpy_array[DType.int64](col)
    var w_s = from_numpy_array[DType.float64](weight)
    var abort_s = from_numpy_array[DType.uint8](abort_flags)

    var fx_p = fx_s.unsafe_ptr()
    var fy_p = fy_s.unsafe_ptr()
    var row_p = row_s.unsafe_ptr()
    var col_p = col_s.unsafe_ptr()
    var w_p = w_s.unsafe_ptr()
    var abort_p = abort_s.unsafe_ptr()

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var d0 = w * chunk
        var d1 = d0 + chunk
        if d1 > n:
            d1 = n
        var d = d0
        while d < d1:
            var x = fx_p[unsafe_offset=d]
            var y = fy_p[unsafe_offset=d]
            if x != x or y != y:
                d += 1
                continue

            var base = d * per_dst
            var m = base

            if use_nearest:
                var i = _floor_int(x + 0.5)
                var j = _floor_int(y + 0.5)
                var ok: Bool
                if periodic and period > 0:
                    i = _imod(i, period)
                    ok = j >= 0 and j < ny
                else:
                    ok = i >= 0 and i < nx and j >= 0 and j < ny
                if not ok:
                    if extrap == "undef":
                        if not _half_cell_in(x, y, nx, ny, periodic):
                            d += 1
                            continue
                    elif extrap == "abort":
                        abort_p[unsafe_offset=d] = 1
                        d += 1
                        continue
                    if not periodic:
                        if i < 0:
                            i = 0
                        if i >= nx:
                            i = nx - 1
                    if j < 0:
                        j = 0
                    if j >= ny:
                        j = ny - 1
                    ok = True
                if ok:
                    row_p[unsafe_offset=m] = Int64(d)
                    col_p[unsafe_offset=m] = Int64(j * nx + i)
                    w_p[unsafe_offset=m] = 1.0
                d += 1
                continue

            if use_cubic:
                var i0 = _floor_int(x)
                var j0 = _floor_int(y)
                var tx = x - Float64(i0)
                var ty = y - Float64(j0)
                var inside = j0 >= 1 and j0 <= ny - 3
                if not periodic:
                    inside = inside and i0 >= 1 and i0 <= nx - 3
                if not inside:
                    if extrap == "undef":
                        if not _half_cell_in(x, y, nx, ny, periodic):
                            d += 1
                            continue
                    elif extrap == "abort":
                        abort_p[unsafe_offset=d] = 1
                        d += 1
                        continue
                    elif extrap == "nearest":
                        var inear = 0
                        var jnear = 0
                        _clip_nearest_ij(x, y, nx, ny, periodic, period, inear, jnear)
                        row_p[unsafe_offset=m] = Int64(d)
                        col_p[unsafe_offset=m] = Int64(jnear * nx + inear)
                        w_p[unsafe_offset=m] = 1.0
                        d += 1
                        continue
                    if not periodic:
                        if i0 < 1:
                            i0 = 1
                        if i0 > nx - 3:
                            i0 = nx - 3
                    if j0 < 1:
                        j0 = 1
                    if j0 > ny - 3:
                        j0 = ny - 3
                    if tx < 0.0:
                        tx = 0.0
                    elif tx > 1.0:
                        tx = 1.0
                    if ty < 0.0:
                        ty = 0.0
                    elif ty > 1.0:
                        ty = 1.0
                var wx0 = _rpn_cubic_w0(tx)
                var wx1 = _rpn_cubic_w1(tx)
                var wx2 = _rpn_cubic_w2(tx)
                var wx3 = _rpn_cubic_w3(tx)
                var wy0 = _rpn_cubic_w0(ty)
                var wy1 = _rpn_cubic_w1(ty)
                var wy2 = _rpn_cubic_w2(ty)
                var wy3 = _rpn_cubic_w3(ty)
                var dj = 0
                while dj < 4:
                    var wj: Float64
                    if dj == 0:
                        wj = wy0
                    elif dj == 1:
                        wj = wy1
                    elif dj == 2:
                        wj = wy2
                    else:
                        wj = wy3
                    var jj = j0 - 1 + dj
                    var di = 0
                    while di < 4:
                        var wi: Float64
                        if di == 0:
                            wi = wx0
                        elif di == 1:
                            wi = wx1
                        elif di == 2:
                            wi = wx2
                        else:
                            wi = wx3
                        var ww = wi * wj
                        if ww != 0.0:
                            var ii = i0 - 1 + di
                            if periodic:
                                ii = _imod(ii, period)
                            row_p[unsafe_offset=m] = Int64(d)
                            col_p[unsafe_offset=m] = Int64(jj * nx + ii)
                            w_p[unsafe_offset=m] = ww
                            m += 1
                        di += 1
                    dj += 1
                d += 1
                continue

            # bilinear into fixed slot range [base, base+4)
            if extrap == "nearest":
                if not _bilin_inside(x, y, nx, ny, periodic, period):
                    var inear = 0
                    var jnear = 0
                    _clip_nearest_ij(x, y, nx, ny, periodic, period, inear, jnear)
                    row_p[unsafe_offset=m] = Int64(d)
                    col_p[unsafe_offset=m] = Int64(jnear * nx + inear)
                    w_p[unsafe_offset=m] = 1.0
                    d += 1
                    continue
            if _emit_bilin_ptr(
                row_p, col_p, w_p, m, d, x, y, nx, ny, extrap, periodic, period
            ):
                abort_p[unsafe_offset=d] = 1
            d += 1

    if n > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        # Sequential: still invoke every worker slot — each owns a dest chunk.
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    # Compact non-zero weights in destination order.
    var m_out = 0
    var d2 = 0
    while d2 < n:
        var base2 = d2 * per_dst
        var s = 0
        while s < per_dst:
            var idx = base2 + s
            var ww = w_s[idx]
            if ww != 0.0:
                if m_out != idx:
                    row_s[m_out] = row_s[idx]
                    col_s[m_out] = col_s[idx]
                    w_s[m_out] = ww
                m_out += 1
            s += 1
        d2 += 1

    var did_abort = False
    var a = 0
    while a < n:
        if Int(abort_s[a]) != 0:
            did_abort = True
            break
        a += 1

    var guard = len(fx_s) + len(fy_s) + len(row_s) + len(col_s) + len(w_s)
    guard += len(abort_s)
    if guard < 0:
        raise Error("build_stencil_weights_fast: impossible span length")

    var out = Python.dict()
    out["row"] = row[0:m_out]
    out["col"] = col[0:m_out]
    out["weight"] = weight[0:m_out]
    out["abort"] = did_abort
    return out


def build_stencil_weights(
    fx_obj: PythonObject,
    fy_obj: PythonObject,
    nx_obj: PythonObject,
    ny_obj: PythonObject,
    method_obj: PythonObject,
    extrap_obj: PythonObject,
    periodic_lon_obj: PythonObject,
    lon_period_obj: PythonObject,
) raises -> PythonObject:
    """List-accumulation stencil COO matching ``vectorized.build_stencil_vectorized``."""
    var np = Python.import_module("numpy")
    var fx = np.ascontiguousarray(fx_obj, dtype=np.float64).reshape(-1)
    var fy = np.ascontiguousarray(fy_obj, dtype=np.float64).reshape(-1)
    var n = Int(py=fx.shape[0])
    var nx = Int(py=nx_obj)
    var ny = Int(py=ny_obj)
    var method = String(py=method_obj)
    var extrap = String(py=extrap_obj)
    var periodic = Bool(py=periodic_lon_obj)
    var period = Int(py=lon_period_obj)
    if period < 1:
        period = nx

    var rows = Python.list()
    var cols = Python.list()
    var wts = Python.list()
    var did_abort = False

    var use_cubic = method == "cubic" and nx >= 4 and ny >= 4
    var use_nearest = method == "nearest" or method == "subnearest"

    var d = 0
    while d < n:
        var x = Float64(py=fx[d])
        var y = Float64(py=fy[d])
        if x != x or y != y:
            d += 1
            continue

        if use_nearest:
            var i = _floor_int(x + 0.5)
            var j = _floor_int(y + 0.5)
            var ok: Bool
            if periodic and period > 0:
                i = _imod(i, period)
                ok = j >= 0 and j < ny
            else:
                ok = i >= 0 and i < nx and j >= 0 and j < ny
            if not ok:
                if extrap == "undef":
                    if not _half_cell_in(x, y, nx, ny, periodic):
                        d += 1
                        continue
                elif extrap == "abort":
                    did_abort = True
                    d += 1
                    continue
                # value / undef-halo
                if not periodic:
                    if i < 0:
                        i = 0
                    if i >= nx:
                        i = nx - 1
                if j < 0:
                    j = 0
                if j >= ny:
                    j = ny - 1
                ok = True
            if ok:
                rows.append(d)
                cols.append(j * nx + i)
                wts.append(1.0)
            d += 1
            continue

        if use_cubic:
            var i0 = _floor_int(x)
            var j0 = _floor_int(y)
            var tx = x - Float64(i0)
            var ty = y - Float64(j0)
            var inside = j0 >= 1 and j0 <= ny - 3
            if not periodic:
                inside = inside and i0 >= 1 and i0 <= nx - 3
            if not inside:
                if extrap == "undef":
                    if not _half_cell_in(x, y, nx, ny, periodic):
                        d += 1
                        continue
                elif extrap == "abort":
                    did_abort = True
                    d += 1
                    continue
                elif extrap == "nearest":
                    var inear = 0
                    var jnear = 0
                    _clip_nearest_ij(x, y, nx, ny, periodic, period, inear, jnear)
                    rows.append(d)
                    cols.append(jnear * nx + inear)
                    wts.append(1.0)
                    d += 1
                    continue
                if not periodic:
                    if i0 < 1:
                        i0 = 1
                    if i0 > nx - 3:
                        i0 = nx - 3
                if j0 < 1:
                    j0 = 1
                if j0 > ny - 3:
                    j0 = ny - 3
                if tx < 0.0:
                    tx = 0.0
                elif tx > 1.0:
                    tx = 1.0
                if ty < 0.0:
                    ty = 0.0
                elif ty > 1.0:
                    ty = 1.0
            var wx0 = _rpn_cubic_w0(tx)
            var wx1 = _rpn_cubic_w1(tx)
            var wx2 = _rpn_cubic_w2(tx)
            var wx3 = _rpn_cubic_w3(tx)
            var wy0 = _rpn_cubic_w0(ty)
            var wy1 = _rpn_cubic_w1(ty)
            var wy2 = _rpn_cubic_w2(ty)
            var wy3 = _rpn_cubic_w3(ty)
            var dj = 0
            while dj < 4:
                var wj: Float64
                if dj == 0:
                    wj = wy0
                elif dj == 1:
                    wj = wy1
                elif dj == 2:
                    wj = wy2
                else:
                    wj = wy3
                var jj = j0 - 1 + dj
                var di = 0
                while di < 4:
                    var wi: Float64
                    if di == 0:
                        wi = wx0
                    elif di == 1:
                        wi = wx1
                    elif di == 2:
                        wi = wx2
                    else:
                        wi = wx3
                    var ww = wi * wj
                    if ww != 0.0:
                        var ii = i0 - 1 + di
                        if periodic:
                            ii = _imod(ii, period)
                        rows.append(d)
                        cols.append(jj * nx + ii)
                        wts.append(ww)
                    di += 1
                dj += 1
            d += 1
            continue

        # bilinear / linear
        if extrap == "nearest":
            if not _bilin_inside(x, y, nx, ny, periodic, period):
                var inear = 0
                var jnear = 0
                _clip_nearest_ij(x, y, nx, ny, periodic, period, inear, jnear)
                rows.append(d)
                cols.append(jnear * nx + inear)
                wts.append(1.0)
                d += 1
                continue
        if _append_bilin(rows, cols, wts, d, x, y, nx, ny, extrap, periodic, period):
            did_abort = True
        d += 1

    var out = Python.dict()
    out["row"] = np.asarray(rows, dtype=np.int64)
    out["col"] = np.asarray(cols, dtype=np.int64)
    out["weight"] = np.asarray(wts, dtype=np.float64)
    out["abort"] = did_abort
    return out

