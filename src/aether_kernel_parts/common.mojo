"""Shared helpers for aether kernel parts."""

from std.python import Python, PythonObject
from std.memory import Pointer


def _writable_1d(
    np: PythonObject, obj: PythonObject, dtype: PythonObject
) raises -> PythonObject:
    """Contiguous, writable, 1-D view (copying only when forced to)."""
    var arr = np.ascontiguousarray(obj, dtype=dtype).reshape(-1)
    if not Bool(py=arr.flags["WRITEABLE"]):
        arr = arr.copy()
    return arr


def _floor_int(x: Float64) -> Int:
    var i = Int(x)
    if x < Float64(i):
        return i - 1
    return i


def _nint_int(x: Float64) -> Int:
    """Fortran ``NINT``: half away from zero."""
    if x >= 0.0:
        return Int(x + 0.5)
    return -Int((-x) + 0.5)


def _imod(i: Int, n: Int) -> Int:
    if n <= 0:
        return i
    var r = i % n
    if r < 0:
        r = r + n
    return r


def _half_cell_in(
    x: Float64, y: Float64, nx: Int, ny: Int, periodic: Bool
) -> Bool:
    """Global pole band: y within 0.5 index on lon-periodic sources only."""
    if not periodic:
        return False
    var slop = 1.0e-4
    if y < -0.5 - slop or y > Float64(ny) - 0.5 + slop:
        return False
    return True


def _bilin_inside(
    x: Float64, y: Float64, nx: Int, ny: Int, periodic: Bool, period: Int
) -> Bool:
    """True when bilinear samples the source index box (matches NumPy)."""
    var i0 = _floor_int(x)
    var j0 = _floor_int(y)
    var ty = y - Float64(j0)
    var ty_abs = ty
    if ty_abs < 0.0:
        ty_abs = -ty_abs
    if j0 == ny - 1 and ty_abs < 1.0e-12:
        if ny >= 2:
            j0 = ny - 2
        else:
            j0 = 0
    if periodic and period > 1:
        # Lon wraps; only the latitude index gates "inside" (matches NumPy).
        return j0 >= 0 and j0 < ny - 1
    return i0 >= 0 and i0 < nx - 1 and j0 >= 0 and j0 < ny - 1


def _clip_nearest_ij(
    x: Float64,
    y: Float64,
    nx: Int,
    ny: Int,
    periodic: Bool,
    period: Int,
    mut i: Int,
    mut j: Int,
):
    """Nearest source index: Fortran NINT of clipped fx, fy (periodic X wraps)."""
    var xc = x
    var yc = y
    if not periodic:
        if xc < 0.0:
            xc = 0.0
        elif nx > 0 and xc > Float64(nx - 1):
            xc = Float64(nx - 1)
    if yc < 0.0:
        yc = 0.0
    elif ny > 0 and yc > Float64(ny - 1):
        yc = Float64(ny - 1)
    i = _nint_int(xc)
    j = _nint_int(yc)
    if periodic and period > 0:
        i = _imod(i, period)
    else:
        if i < 0:
            i = 0
        if nx > 0 and i >= nx:
            i = nx - 1
    if j < 0:
        j = 0
    if ny > 0 and j >= ny:
        j = ny - 1


def _rpn_cubic_w0(t: Float64) -> Float64:
    # librmn interp_mod.cubic weights on (i-1, i, i+1, i+2); dx = t.
    return -t * (t - 2.0) * (t - 1.0) / 6.0


def _rpn_cubic_w1(t: Float64) -> Float64:
    return (t - 2.0) * (t - 1.0) * (t + 1.0) / 2.0


def _rpn_cubic_w2(t: Float64) -> Float64:
    return -t * (t - 2.0) * (t + 1.0) / 2.0


def _rpn_cubic_w3(t: Float64) -> Float64:
    return t * (t - 1.0) * (t + 1.0) / 6.0


def _nworkers(n: Int) raises -> Int:
    var os = Python.import_module("os")
    var w = Int(py=os.cpu_count())
    if w < 1:
        w = 1
    if w > n:
        w = n
    if w > 64:
        w = 64
    return w


def _append_bilin(
    rows: PythonObject,
    cols: PythonObject,
    wts: PythonObject,
    d: Int,
    x: Float64,
    y: Float64,
    nx: Int,
    ny: Int,
    extrap: String,
    periodic: Bool,
    period: Int,
) raises -> Bool:
    """Append bilinear COO for one dest. Returns True if point was OOB (abort)."""
    var i0 = _floor_int(x)
    var j0 = _floor_int(y)
    var tx = x - Float64(i0)
    var ty = y - Float64(j0)

    # Exact last latitude row: allow ty=0 sampling (matches NumPy).
    var ty_abs = ty
    if ty_abs < 0.0:
        ty_abs = -ty_abs
    if j0 == ny - 1 and ty_abs < 1.0e-12:
        if ny >= 2:
            j0 = ny - 2
            ty = 1.0
        else:
            j0 = 0
            ty = 0.0

    var inside: Bool
    if periodic and period > 1:
        i0 = _imod(i0, period)
        inside = j0 >= 0 and j0 < ny - 1
    else:
        inside = i0 >= 0 and i0 < nx - 1 and j0 >= 0 and j0 < ny - 1

    if not inside:
        if extrap == "undef":
            if not _half_cell_in(x, y, nx, ny, periodic):
                return False
            # Half-cell halo: VALUE-clamp (do not linear-past-edge).
        elif extrap == "abort":
            return True
        # maximum/minimum: edge-pair bilinear with tx/ty past [0,1] (Spooki).
        # value / undef-halo: clamp t→0|1.
        var edge_extrap = extrap == "maximum" or extrap == "minimum"
        if not periodic:
            if i0 < 0:
                i0 = 0
                if not edge_extrap:
                    tx = 0.0
            elif nx > 1 and i0 > nx - 2:
                i0 = nx - 2
                if not edge_extrap:
                    tx = 1.0
        if j0 < 0:
            j0 = 0
            if not edge_extrap:
                ty = 0.0
        elif ny > 1 and j0 > ny - 2:
            j0 = ny - 2
            if not edge_extrap:
                ty = 1.0
        if edge_extrap:
            tx = x - Float64(i0)
            ty = y - Float64(j0)
        else:
            if tx < 0.0:
                tx = 0.0
            elif tx > 1.0:
                tx = 1.0
            if ty < 0.0:
                ty = 0.0
            elif ty > 1.0:
                ty = 1.0
        if periodic and period > 1:
            i0 = _imod(i0, period)

    var j1 = j0 + 1
    if j1 >= ny:
        j1 = ny - 1
    var i1: Int
    if not (periodic and period > 1):
        i1 = i0 + 1
        if i1 >= nx:
            i1 = nx - 1
    else:
        i1 = _imod(i0 + 1, period)

    var w00 = (1.0 - tx) * (1.0 - ty)
    var w10 = tx * (1.0 - ty)
    var w01 = (1.0 - tx) * ty
    var w11 = tx * ty
    if w00 != 0.0:
        rows.append(d)
        cols.append(j0 * nx + i0)
        wts.append(w00)
    if w10 != 0.0:
        rows.append(d)
        cols.append(j0 * nx + i1)
        wts.append(w10)
    if w01 != 0.0:
        rows.append(d)
        cols.append(j1 * nx + i0)
        wts.append(w01)
    if w11 != 0.0:
        rows.append(d)
        cols.append(j1 * nx + i1)
        wts.append(w11)
    return False


def _emit_bilin_ptr[
    o_r: MutOrigin, o_c: MutOrigin, o_w: MutOrigin
](
    row_p: Pointer[Int64, o_r],
    col_p: Pointer[Int64, o_c],
    w_p: Pointer[Float64, o_w],
    mut m: Int,
    d: Int,
    x: Float64,
    y: Float64,
    nx: Int,
    ny: Int,
    extrap: String,
    periodic: Bool,
    period: Int,
) -> Bool:
    """Bilinear COO via raw pointers (safe for parallelize). True if abort."""
    var i0 = _floor_int(x)
    var j0 = _floor_int(y)
    var tx = x - Float64(i0)
    var ty = y - Float64(j0)

    var ty_abs = ty
    if ty_abs < 0.0:
        ty_abs = -ty_abs
    if j0 == ny - 1 and ty_abs < 1.0e-12:
        if ny >= 2:
            j0 = ny - 2
            ty = 1.0
        else:
            j0 = 0
            ty = 0.0

    var inside: Bool
    if periodic and period > 1:
        i0 = _imod(i0, period)
        inside = j0 >= 0 and j0 < ny - 1
    else:
        inside = i0 >= 0 and i0 < nx - 1 and j0 >= 0 and j0 < ny - 1

    if not inside:
        if extrap == "undef":
            if not _half_cell_in(x, y, nx, ny, periodic):
                return False
        elif extrap == "abort":
            return True
        var edge_extrap = extrap == "maximum" or extrap == "minimum"
        if not periodic:
            if i0 < 0:
                i0 = 0
                if not edge_extrap:
                    tx = 0.0
            elif nx > 1 and i0 > nx - 2:
                i0 = nx - 2
                if not edge_extrap:
                    tx = 1.0
        if j0 < 0:
            j0 = 0
            if not edge_extrap:
                ty = 0.0
        elif ny > 1 and j0 > ny - 2:
            j0 = ny - 2
            if not edge_extrap:
                ty = 1.0
        if edge_extrap:
            tx = x - Float64(i0)
            ty = y - Float64(j0)
        else:
            if tx < 0.0:
                tx = 0.0
            elif tx > 1.0:
                tx = 1.0
            if ty < 0.0:
                ty = 0.0
            elif ty > 1.0:
                ty = 1.0
        if periodic and period > 1:
            i0 = _imod(i0, period)

    var j1 = j0 + 1
    if j1 >= ny:
        j1 = ny - 1
    var i1: Int
    if not (periodic and period > 1):
        i1 = i0 + 1
        if i1 >= nx:
            i1 = nx - 1
    else:
        i1 = _imod(i0 + 1, period)

    var w00 = (1.0 - tx) * (1.0 - ty)
    var w10 = tx * (1.0 - ty)
    var w01 = (1.0 - tx) * ty
    var w11 = tx * ty
    if w00 != 0.0:
        row_p[unsafe_offset=m] = Int64(d)
        col_p[unsafe_offset=m] = Int64(j0 * nx + i0)
        w_p[unsafe_offset=m] = w00
        m += 1
    if w10 != 0.0:
        row_p[unsafe_offset=m] = Int64(d)
        col_p[unsafe_offset=m] = Int64(j0 * nx + i1)
        w_p[unsafe_offset=m] = w10
        m += 1
    if w01 != 0.0:
        row_p[unsafe_offset=m] = Int64(d)
        col_p[unsafe_offset=m] = Int64(j1 * nx + i0)
        w_p[unsafe_offset=m] = w01
        m += 1
    if w11 != 0.0:
        row_p[unsafe_offset=m] = Int64(d)
        col_p[unsafe_offset=m] = Int64(j1 * nx + i1)
        w_p[unsafe_offset=m] = w11
        m += 1
    return False


def _emit_bilin_span[
    o_r: MutOrigin, o_c: MutOrigin, o_w: MutOrigin
](
    row_s: Span[Int64, o_r],
    col_s: Span[Int64, o_c],
    w_s: Span[Float64, o_w],
    mut m: Int,
    d: Int,
    x: Float64,
    y: Float64,
    nx: Int,
    ny: Int,
    extrap: String,
    periodic: Bool,
    period: Int,
) raises -> Bool:
    """Bilinear COO for one dest into preallocated spans. True if OOB (abort)."""
    var i0 = _floor_int(x)
    var j0 = _floor_int(y)
    var tx = x - Float64(i0)
    var ty = y - Float64(j0)

    var ty_abs = ty
    if ty_abs < 0.0:
        ty_abs = -ty_abs
    if j0 == ny - 1 and ty_abs < 1.0e-12:
        if ny >= 2:
            j0 = ny - 2
            ty = 1.0
        else:
            j0 = 0
            ty = 0.0

    var inside: Bool
    if periodic and period > 1:
        i0 = _imod(i0, period)
        inside = j0 >= 0 and j0 < ny - 1
    else:
        inside = i0 >= 0 and i0 < nx - 1 and j0 >= 0 and j0 < ny - 1

    if not inside:
        if extrap == "undef":
            if not _half_cell_in(x, y, nx, ny, periodic):
                return False
        elif extrap == "abort":
            return True
        var edge_extrap = extrap == "maximum" or extrap == "minimum"
        if not periodic:
            if i0 < 0:
                i0 = 0
                if not edge_extrap:
                    tx = 0.0
            elif nx > 1 and i0 > nx - 2:
                i0 = nx - 2
                if not edge_extrap:
                    tx = 1.0
        if j0 < 0:
            j0 = 0
            if not edge_extrap:
                ty = 0.0
        elif ny > 1 and j0 > ny - 2:
            j0 = ny - 2
            if not edge_extrap:
                ty = 1.0
        if edge_extrap:
            tx = x - Float64(i0)
            ty = y - Float64(j0)
        else:
            if tx < 0.0:
                tx = 0.0
            elif tx > 1.0:
                tx = 1.0
            if ty < 0.0:
                ty = 0.0
            elif ty > 1.0:
                ty = 1.0
        if periodic and period > 1:
            i0 = _imod(i0, period)

    var j1 = j0 + 1
    if j1 >= ny:
        j1 = ny - 1
    var i1: Int
    if not (periodic and period > 1):
        i1 = i0 + 1
        if i1 >= nx:
            i1 = nx - 1
    else:
        i1 = _imod(i0 + 1, period)

    var w00 = (1.0 - tx) * (1.0 - ty)
    var w10 = tx * (1.0 - ty)
    var w01 = (1.0 - tx) * ty
    var w11 = tx * ty
    if w00 != 0.0:
        row_s[m] = Int64(d)
        col_s[m] = Int64(j0 * nx + i0)
        w_s[m] = w00
        m += 1
    if w10 != 0.0:
        row_s[m] = Int64(d)
        col_s[m] = Int64(j0 * nx + i1)
        w_s[m] = w10
        m += 1
    if w01 != 0.0:
        row_s[m] = Int64(d)
        col_s[m] = Int64(j1 * nx + i0)
        w_s[m] = w01
        m += 1
    if w11 != 0.0:
        row_s[m] = Int64(d)
        col_s[m] = Int64(j1 * nx + i1)
        w_s[m] = w11
        m += 1
    return False

