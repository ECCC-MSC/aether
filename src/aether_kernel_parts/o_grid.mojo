"""ORCA / tripole (grtyp O) georef kernels."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from std.memory import Pointer
from aether_kernel_parts.common import _writable_1d, _nworkers
from aether_kernel_parts.ocean_bdy import ocean_neighbor


# --- ORCA / tripole (grtyp O): georef GeoRef_Type_O ---------------------------------

comptime _O_BARY_PREC = 1e-5
comptime _O_TINY = 1e-10


def _o_bary_inside(
    x: Float64,
    y: Float64,
    x0: Float64,
    y0: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
) -> Bool:
    var denom = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if denom == 0.0:
        return False
    var w = 1.0 / denom
    var xa = x0 - x
    var ya = y0 - y
    var xb = x1 - x
    var yb = y1 - y
    var xc = x2 - x
    var yc = y2 - y
    var b0 = (xb * yc - xc * yb) * w
    var b1 = (xc * ya - xa * yc) * w
    var b2 = 1.0 - b0 - b1
    return b0 >= -_O_BARY_PREC and b1 >= -_O_BARY_PREC and b2 >= -_O_BARY_PREC


def _o_dateline_adjust(
    lon_q: Float64,
    lon0_in: Float64,
    lon1_in: Float64,
    lon2_in: Float64,
    lon3_in: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    var lon0 = lon0_in
    var lon1 = lon1_in
    var lon2 = lon2_in
    var lon3 = lon3_in
    if lon_q > 90.0:
        if lon0 < 0.0:
            lon0 += 360.0
        if lon1 < 0.0:
            lon1 += 360.0
        if lon2 < 0.0:
            lon2 += 360.0
        if lon3 < 0.0:
            lon3 += 360.0
    elif lon_q < -90.0:
        if lon0 > 0.0:
            lon0 -= 360.0
        if lon1 > 0.0:
            lon1 -= 360.0
        if lon2 > 0.0:
            lon2 -= 360.0
        if lon3 > 0.0:
            lon3 -= 360.0
    return (lon0, lon1, lon2, lon3)


def _o_within_cell(
    lon_q: Float64,
    lat_q: Float64,
    lon0_in: Float64,
    lat0: Float64,
    lon1_in: Float64,
    lat1: Float64,
    lon2_in: Float64,
    lat2: Float64,
    lon3_in: Float64,
    lat3: Float64,
) -> Tuple[
    Bool, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64
]:
    var adj = _o_dateline_adjust(lon_q, lon0_in, lon1_in, lon2_in, lon3_in)
    var lon0 = adj[0]
    var lon1 = adj[1]
    var lon2 = adj[2]
    var lon3 = adj[3]
    var t0 = _o_bary_inside(lon_q, lat_q, lon0, lat0, lon1, lat1, lon2, lat2)
    var t1 = _o_bary_inside(lon_q, lat_q, lon0, lat0, lon2, lat2, lon3, lat3)
    return (t0 or t1, lon0, lat0, lon1, lat1, lon2, lat2, lon3, lat3)


def _o_vertex_map(
    lon0: Float64,
    lat0: Float64,
    lon1: Float64,
    lat1: Float64,
    lon2: Float64,
    lat2: Float64,
    lon3: Float64,
    lat3: Float64,
    lon_q: Float64,
    lat_q: Float64,
) -> Tuple[Bool, Float64, Float64]:
    var p0x = lon0
    var p0y = lat0
    var p1x = lon1
    var p1y = lat1
    var p2x = lon2
    var p2y = lat2
    var p3x = lon3
    var p3y = lat3
    if p0y == p1y:
        p0y -= 1e-5
    if p0x == p3x:
        p0x -= 1e-5
    var den_y = p0y - p1y
    var den_x = p0x - p3x
    if den_y == 0.0 or den_x == 0.0:
        return (False, 0.0, 0.0)
    var wydy = (lat_q - p0y) / den_y
    var y3dy = (p3y - p0y) / den_y
    var y2dy = (p2y - p0y) / den_y
    var wxdx = (lon_q - p0x) / den_x
    var x1dx = (p1x - p0x) / den_x
    var x2dx = (p2x - p0x) / den_x
    var wxy = lon_q * lat_q
    var xy0 = p0x * p0y
    var xy1 = p1x * p1y
    var xy2 = p2x * p2y
    var xy3 = p3x * p3y
    var ax = (lon_q - p0x) + (p1x - p0x) * wydy
    var a3x = (p3x - p0x) + (p1x - p0x) * y3dy
    var a2x = (p2x - p0x) + (p1x - p0x) * y2dy
    var ay = (lat_q - p0y) + (p3y - p0y) * wxdx
    var a1y = (p1y - p0y) + (p3y - p0y) * x1dx
    var a2y = (p2y - p0y) + (p3y - p0y) * x2dx
    var bx = wxy - xy0 + (xy1 - xy0) * wydy
    var b3x = xy3 - xy0 + (xy1 - xy0) * y3dy
    var b2x = xy2 - xy0 + (xy1 - xy0) * y2dy
    var by = wxy - xy0 + (xy3 - xy0) * wxdx
    var b1y = xy1 - xy0 + (xy3 - xy0) * x1dx
    var b2y = xy2 - xy0 + (xy3 - xy0) * x2dx
    if a3x == 0.0 or a1y == 0.0:
        return (False, 0.0, 0.0)
    ax = ax / a3x
    ay = ay / a1y
    a2x = a2x / a3x
    a2y = a2y / a1y
    var den_vx = b2x - b3x * a2x
    var den_vy = b2y - b1y * a2y
    if den_vx == 0.0 or den_vy == 0.0:
        return (False, 0.0, 0.0)
    var lx = ax + (1.0 - a2x) * (bx - b3x * ax) / den_vx
    var ly = ay + (1.0 - a2y) * (by - b1y * ay) / den_vy
    return (True, lx, ly)


def _o_corner_ids(
    idx: Int, nx: Int, dx: Int, dy: Int
) -> Tuple[Int, Int, Int, Int]:
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    if dx == -1 and dy == -1:
        i0 = idx - nx - 1
        i1 = idx - 1
        i2 = idx
        i3 = idx - nx
    elif dx == 0 and dy == -1:
        i0 = idx - nx
        i1 = idx
        i2 = idx + 1
        i3 = idx - nx + 1
    elif dx == -1 and dy == 0:
        i0 = idx - 1
        i1 = idx + nx - 1
        i2 = idx + nx
        i3 = idx
    else:
        i0 = idx
        i1 = idx + nx
        i2 = idx + nx + 1
        i3 = idx + 1
    return (i0, i1, i2, i3)


def _o_corner_ids_bdy(
    idx: Int,
    nx: Int,
    ny: Int,
    dx: Int,
    dy: Int,
    webdy: Bool,
    werepeat: Int,
    nrepeat: Int,
    nbdy: Int,
) -> Tuple[Int, Int, Int, Int]:
    """Four flat corner indices with ocean folds (NumPy ``_cell_corners``)."""
    var i_seed = idx - (idx // nx) * nx
    var j_seed = idx // nx
    var r0_di: Int
    var r0_dj: Int
    var r1_di: Int
    var r1_dj: Int
    var r2_di: Int
    var r2_dj: Int
    var r3_di: Int
    var r3_dj: Int
    if dx == -1 and dy == -1:
        r0_di = -1
        r0_dj = -1
        r1_di = -1
        r1_dj = 0
        r2_di = 0
        r2_dj = 0
        r3_di = 0
        r3_dj = -1
    elif dx == 0 and dy == -1:
        r0_di = 0
        r0_dj = -1
        r1_di = 0
        r1_dj = 0
        r2_di = 1
        r2_dj = 0
        r3_di = 1
        r3_dj = -1
    elif dx == -1 and dy == 0:
        r0_di = -1
        r0_dj = 0
        r1_di = -1
        r1_dj = 1
        r2_di = 0
        r2_dj = 1
        r3_di = 0
        r3_dj = 0
    else:
        r0_di = 0
        r0_dj = 0
        r1_di = 0
        r1_dj = 1
        r2_di = 1
        r2_dj = 1
        r3_di = 1
        r3_dj = 0
    var ii0: Int = 0
    var jj0: Int = 0
    var ii1: Int = 0
    var jj1: Int = 0
    var ii2: Int = 0
    var jj2: Int = 0
    var ii3: Int = 0
    var jj3: Int = 0
    ocean_neighbor(
        i_seed, j_seed, r0_di, r0_dj, nx, ny, webdy, werepeat, nrepeat, nbdy, ii0, jj0
    )
    ocean_neighbor(
        i_seed, j_seed, r1_di, r1_dj, nx, ny, webdy, werepeat, nrepeat, nbdy, ii1, jj1
    )
    ocean_neighbor(
        i_seed, j_seed, r2_di, r2_dj, nx, ny, webdy, werepeat, nrepeat, nbdy, ii2, jj2
    )
    ocean_neighbor(
        i_seed, j_seed, r3_di, r3_dj, nx, ny, webdy, werepeat, nrepeat, nbdy, ii3, jj3
    )
    return (jj0 * nx + ii0, jj1 * nx + ii1, jj2 * nx + ii2, jj3 * nx + ii3)


def _o_vertex_val_s[
    o: MutOrigin
](
    data_p: Pointer[Float64, o],
    ni: Int,
    nj: Int,
    x_in: Float64,
    y_in: Float64,
) -> Float64:
    var x = x_in
    var y = y_in
    if x < 0.0:
        x = 0.0
    if y < 0.0:
        y = 0.0
    if x > Float64(ni - 1):
        x = Float64(ni - 1)
    if y > Float64(nj - 1):
        y = Float64(nj - 1)
    var i = Int(x)
    var j = Int(y)
    var fx = x - Float64(i)
    var fy = y - Float64(j)
    var i1 = i + 1
    if i1 > ni - 1:
        i1 = ni - 1
    var j1 = j + 1
    if j1 > nj - 1:
        j1 = nj - 1
    var c0 = data_p[unsafe_offset = j * ni + i]
    var c1 = data_p[unsafe_offset = j * ni + i1]
    var c3 = data_p[unsafe_offset = j1 * ni + i]
    var c2 = data_p[unsafe_offset = j1 * ni + i1]
    if fx > _O_TINY:
        var d = c0 - c1
        if d >= 180.0:
            c1 += 360.0
        elif d < -180.0:
            c1 -= 360.0
        d = c3 - c2
        if d >= 180.0:
            c2 += 360.0
        elif d < -180.0:
            c2 -= 360.0
        c0 = c0 + (c1 - c0) * fx
        c3 = c3 + (c2 - c3) * fx
    if fy > _O_TINY:
        var d2 = c0 - c3
        if d2 >= 180.0:
            c3 += 360.0
        elif d2 < -180.0:
            c3 -= 360.0
        c0 = c0 + (c3 - c0) * fy
    return c0


def o_ll_to_xy(
    lon_flat_obj: PythonObject,
    lat_flat_obj: PythonObject,
    lon_q_obj: PythonObject,
    lat_q_obj: PythonObject,
    seeds_obj: PythonObject,
    fx_obj: PythonObject,
    fy_obj: PythonObject,
    opts_obj: PythonObject,
) raises -> PythonObject:
    """GeoRef_LL2XY_O cell map from precomputed KD seeds flat (n*k,) int64.

    opts = (nx, ny, k) or (nx, ny, k, webdy, werepeat, nrepeat, nbdy_code).
    """
    var np = Python.import_module("numpy")
    var nx = Int(py=opts_obj[0])
    var ny = Int(py=opts_obj[1])
    var k = Int(py=opts_obj[2])
    var webdy = False
    var werepeat = 0
    var nrepeat = 0
    var nbdy = 0
    var n_opts = Int(py=len(opts_obj))
    if n_opts >= 7:
        webdy = Int(py=opts_obj[3]) != 0
        werepeat = Int(py=opts_obj[4])
        nrepeat = Int(py=opts_obj[5])
        nbdy = Int(py=opts_obj[6])
    var use_bdy = webdy or nbdy != 0
    var n_mesh = nx * ny
    var lon_flat = _writable_1d(np, lon_flat_obj, np.float64)
    var lat_flat = _writable_1d(np, lat_flat_obj, np.float64)
    var lon_q = _writable_1d(np, lon_q_obj, np.float64)
    var lat_q = _writable_1d(np, lat_q_obj, np.float64)
    var seeds = _writable_1d(np, seeds_obj, np.int64)
    var fx = _writable_1d(np, fx_obj, np.float64)
    var fy = _writable_1d(np, fy_obj, np.float64)
    var n = Int(py=lon_q.shape[0])

    var lon_s = from_numpy_array[DType.float64](lon_flat)
    var lat_s = from_numpy_array[DType.float64](lat_flat)
    var lonq_s = from_numpy_array[DType.float64](lon_q)
    var latq_s = from_numpy_array[DType.float64](lat_q)
    var seeds_s = from_numpy_array[DType.int64](seeds)
    var fx_s = from_numpy_array[DType.float64](fx)
    var fy_s = from_numpy_array[DType.float64](fy)
    var lon_p = lon_s.unsafe_ptr()
    var lat_p = lat_s.unsafe_ptr()
    var lonq_p = lonq_s.unsafe_ptr()
    var latq_p = latq_s.unsafe_ptr()
    var seeds_p = seeds_s.unsafe_ptr()
    var fx_p = fx_s.unsafe_ptr()
    var fy_p = fy_s.unsafe_ptr()

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var d = i0
        while d < i1:
            var lq = lonq_p[unsafe_offset=d]
            var aq = latq_p[unsafe_offset=d]
            var found = False
            var s = 0
            while s < k and not found:
                var idx = Int(seeds_p[unsafe_offset = d * k + s])
                if idx >= 0 and idx < n_mesh:
                    var oi = 0
                    while oi < 4 and not found:
                        var dx: Int
                        var dy: Int
                        if oi == 0:
                            dx = -1
                            dy = -1
                        elif oi == 1:
                            dx = 0
                            dy = -1
                        elif oi == 2:
                            dx = -1
                            dy = 0
                        else:
                            dx = 0
                            dy = 0
                        var c0: Int
                        var c1: Int
                        var c2: Int
                        var c3: Int
                        var corners_ok = True
                        if use_bdy:
                            var ids = _o_corner_ids_bdy(
                                idx,
                                nx,
                                ny,
                                dx,
                                dy,
                                webdy,
                                werepeat,
                                nrepeat,
                                nbdy,
                            )
                            c0 = ids[0]
                            c1 = ids[1]
                            c2 = ids[2]
                            c3 = ids[3]
                        else:
                            var ids2 = _o_corner_ids(idx, nx, dx, dy)
                            c0 = ids2[0]
                            c1 = ids2[1]
                            c2 = ids2[2]
                            c3 = ids2[3]
                            if (
                                c0 < 0
                                or c1 < 0
                                or c2 < 0
                                or c3 < 0
                                or c0 >= n_mesh
                                or c1 >= n_mesh
                                or c2 >= n_mesh
                                or c3 >= n_mesh
                            ):
                                corners_ok = False
                        if corners_ok:
                            var wc = _o_within_cell(
                                lq,
                                aq,
                                lon_p[unsafe_offset=c0],
                                lat_p[unsafe_offset=c0],
                                lon_p[unsafe_offset=c1],
                                lat_p[unsafe_offset=c1],
                                lon_p[unsafe_offset=c2],
                                lat_p[unsafe_offset=c2],
                                lon_p[unsafe_offset=c3],
                                lat_p[unsafe_offset=c3],
                            )
                            if wc[0]:
                                var vm = _o_vertex_map(
                                    wc[1],
                                    wc[2],
                                    wc[3],
                                    wc[4],
                                    wc[5],
                                    wc[6],
                                    wc[7],
                                    wc[8],
                                    lq,
                                    aq,
                                )
                                if vm[0]:
                                    var j = idx // nx
                                    var i = idx - j * nx
                                    fx_p[unsafe_offset=d] = vm[1] + Float64(i + dx)
                                    fy_p[unsafe_offset=d] = vm[2] + Float64(j + dy)
                                    found = True
                        oi += 1
                s += 1
            d += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = (
        len(lon_s)
        + len(lat_s)
        + len(lonq_s)
        + len(latq_s)
        + len(seeds_s)
        + len(fx_s)
        + len(fy_s)
    )
    if guard < 0:
        raise Error("o_ll_to_xy: impossible span length")
    return Python.none()


def o_xy_to_ll(
    lon_flat_obj: PythonObject,
    lat_flat_obj: PythonObject,
    x_obj: PythonObject,
    y_obj: PythonObject,
    out_lon_obj: PythonObject,
    out_lat_obj: PythonObject,
    nx_obj: PythonObject,
    ny_obj: PythonObject,
) raises -> PythonObject:
    """GeoRef_XY2LL_O bilinear sample of 2D AX/AY."""
    var np = Python.import_module("numpy")
    var nx = Int(py=nx_obj)
    var ny = Int(py=ny_obj)
    var lon_flat = _writable_1d(np, lon_flat_obj, np.float64)
    var lat_flat = _writable_1d(np, lat_flat_obj, np.float64)
    var x_arr = _writable_1d(np, x_obj, np.float64)
    var y_arr = _writable_1d(np, y_obj, np.float64)
    var out_lon = _writable_1d(np, out_lon_obj, np.float64)
    var out_lat = _writable_1d(np, out_lat_obj, np.float64)
    var n = Int(py=x_arr.shape[0])

    var lon_s = from_numpy_array[DType.float64](lon_flat)
    var lat_s = from_numpy_array[DType.float64](lat_flat)
    var x_s = from_numpy_array[DType.float64](x_arr)
    var y_s = from_numpy_array[DType.float64](y_arr)
    var olon_s = from_numpy_array[DType.float64](out_lon)
    var olat_s = from_numpy_array[DType.float64](out_lat)
    var lon_p = lon_s.unsafe_ptr()
    var lat_p = lat_s.unsafe_ptr()
    var x_p = x_s.unsafe_ptr()
    var y_p = y_s.unsafe_ptr()
    var olon_p = olon_s.unsafe_ptr()
    var olat_p = olat_s.unsafe_ptr()

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var d = i0
        while d < i1:
            olon_p[unsafe_offset=d] = _o_vertex_val_s(
                lon_p, nx, ny, x_p[unsafe_offset=d], y_p[unsafe_offset=d]
            )
            olat_p[unsafe_offset=d] = _o_vertex_val_s(
                lat_p, nx, ny, x_p[unsafe_offset=d], y_p[unsafe_offset=d]
            )
            d += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = len(lon_s) + len(lat_s) + len(x_s) + len(y_s) + len(olon_s) + len(olat_s)
    if guard < 0:
        raise Error("o_xy_to_ll: impossible span length")
    return Python.none()
