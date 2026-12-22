"""Spooki SpatialWeightedAveraging neighbourhood mean (parallel over cells)."""

from std.math import acos, ceil, cos, exp, sin, sqrt
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array

from aether_kernel_parts.common import _nworkers, _writable_1d

comptime DEG2RAD = 0.017453292519943295
comptime DX_EPS = 1.0e-6


def _hypot(a: Float64, b: Float64) -> Float64:
    return sqrt(a * a + b * b)


def _ez_calcdist_km(
    lat0: Float64,
    lon0: Float64,
    lat1: Float64,
    lon1: Float64,
    radius_m: Float64,
) -> Float64:
    """librmn ``c_ez_calcdist`` great-circle distance in km (lat/lon degrees)."""
    var rlat0 = lat0 * DEG2RAD
    var rlat1 = lat1 * DEG2RAD
    var rlon0 = lon0 * DEG2RAD
    var rlon1 = lon1 * DEG2RAD
    var c = (
        cos(rlat0) * cos(rlat1) * cos(rlon0 - rlon1)
        + sin(rlat0) * sin(rlat1)
    )
    if c > 1.0:
        c = 1.0
    elif c < -1.0:
        c = -1.0
    # Match C: cast metres to float before /1000.
    var dm = Float64(Float32(radius_m * acos(c)))
    return dm / 1000.0


def _edge_margins_km(
    dx_loc: Float64,
    dy_loc: Float64,
    search_radius: Float64,
    nx: Int,
    ny: Int,
) -> Tuple[Int, Int]:
    var r_m = search_radius * 1000.0
    var dx = dx_loc
    var dy = dy_loc
    if dx <= DX_EPS:
        dx = DX_EPS
    if dy <= DX_EPS:
        dy = DX_EPS
    var ri = Int(ceil(r_m / dx))
    var rj = Int(ceil(r_m / dy))
    if ri < 1:
        ri = 1
    if rj < 1:
        rj = 1
    if ri > nx:
        ri = nx
    if rj > ny:
        rj = ny
    return ri, rj


def _gate_ok(
    has_gate: Int,
    thr: Float64,
    v0: Float64,
    v1: Float64,
) -> Bool:
    if has_gate == 0:
        return True
    if thr != thr:  # NaN → unused
        return True
    # Spooki: NaN gate values make fabs(...) <= thr false.
    if v0 != v0 or v1 != v1:
        return False
    var d = v1 - v0
    if d < 0.0:
        d = -d
    return d <= thr


def spatial_weighted_average(
    field_obj: PythonObject,
    out_obj: PythonObject,
    geo_obj: PythonObject,
    gates_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """Neighbourhood weighted mean into ``out``.

    ``field`` / ``out``: contiguous ``(nlev, ny*nx)`` float64.
    ``geo_obj``: ``(lon, lat, dx, dy)`` 1-D float64 (dx/dy unused for POINTS).
    ``gates_obj``: ``(me, mg, slx)`` 1-D float64 gate fields.
    ``meta``: see ``aether.spatial`` Mojo dispatcher.
    """
    var np = Python.import_module("numpy")
    var field = _writable_1d(np, field_obj, np.float64)
    var out = _writable_1d(np, out_obj, np.float64)
    var lon = _writable_1d(np, geo_obj[0], np.float64)
    var lat = _writable_1d(np, geo_obj[1], np.float64)
    var dx = _writable_1d(np, geo_obj[2], np.float64)
    var dy = _writable_1d(np, geo_obj[3], np.float64)
    var ri_row = _writable_1d(np, geo_obj[4], np.int64)
    var me = _writable_1d(np, gates_obj[0], np.float64)
    var mg = _writable_1d(np, gates_obj[1], np.float64)
    var slx = _writable_1d(np, gates_obj[2], np.float64)

    var ny = Int(py=meta_obj[0])
    var nx = Int(py=meta_obj[1])
    var nlev = Int(py=meta_obj[2])
    var search_radius = Float64(py=meta_obj[3])
    var smooth_h = Float64(py=meta_obj[4])
    var dist_mode = Int(py=meta_obj[5])  # 0 points, 1 km
    var kernel_mode = Int(py=meta_obj[6])  # 0 uniform, 1 gaussian
    var wrap_x = Int(py=meta_obj[7])
    var exclude_edges = Int(py=meta_obj[8])
    var fill_value = Float64(py=meta_obj[9])
    var earth_m = Float64(py=meta_obj[10])
    var has_me = Int(py=meta_obj[11])
    var has_mg = Int(py=meta_obj[12])
    var has_slx = Int(py=meta_obj[13])
    var alt_max = Float64(py=meta_obj[14])
    var land_max = Float64(py=meta_obj[15])
    var slope_max = Float64(py=meta_obj[16])
    var ri = Int(py=meta_obj[17])
    var rj = Int(py=meta_obj[18])
    var ri_edge_pts = Int(py=meta_obj[19])
    var rj_edge_pts = Int(py=meta_obj[20])
    var repeated_lon = Int(py=meta_obj[21])
    var min_value = Float64(py=meta_obj[22])
    var max_value = Float64(py=meta_obj[23])

    var ncell = ny * nx
    if ncell < 1 or nlev < 1:
        return out

    var field_s = from_numpy_array[DType.float64](field)
    var out_s = from_numpy_array[DType.float64](out)
    var lon_s = from_numpy_array[DType.float64](lon)
    var lat_s = from_numpy_array[DType.float64](lat)
    var dx_s = from_numpy_array[DType.float64](dx)
    var dy_s = from_numpy_array[DType.float64](dy)
    var ri_row_s = from_numpy_array[DType.int64](ri_row)
    var me_s = from_numpy_array[DType.float64](me)
    var mg_s = from_numpy_array[DType.float64](mg)
    var slx_s = from_numpy_array[DType.float64](slx)

    var Fp = field_s.unsafe_ptr()
    var Op = out_s.unsafe_ptr()
    var Lonp = lon_s.unsafe_ptr()
    var Latp = lat_s.unsafe_ptr()
    var _ = dx_s.unsafe_ptr()
    var _ = dy_s.unsafe_ptr()
    var Rip = ri_row_s.unsafe_ptr()
    var Mep = me_s.unsafe_ptr()
    var Mgp = mg_s.unsafe_ptr()
    var Sp = slx_s.unsafe_ptr()

    var workers = _nworkers(ncell)
    if workers < 1:
        workers = 1
    var chunk = (ncell + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work(w: Int) {var}:
        var t0 = w * chunk
        var t1 = t0 + chunk
        if t1 > ncell:
            t1 = ncell
        var t = t0
        while t < t1:
            var j = t // nx
            var i = t - j * nx
            var ri_loc = ri
            if dist_mode == 1:
                ri_loc = Int(Rip[unsafe_offset=j])
                if ri_loc < 1:
                    ri_loc = 1

            if exclude_edges != 0:
                var ri_e = ri_edge_pts
                var rj_e = rj_edge_pts
                var rp = ri_e
                if rj_e > rp:
                    rp = rj_e
                var incomplete = False
                var pt = j * nx + i
                if pt <= rp * nx:
                    incomplete = True
                elif pt >= (ny - rp) * nx:
                    incomplete = True
                elif i < rp or i >= nx - rp:
                    incomplete = True
                if incomplete:
                    var lev0 = 0
                    while lev0 < nlev:
                        Op[unsafe_offset = lev0 * ncell + t] = fill_value
                        lev0 += 1
                    t += 1
                    continue

            var me0 = 0.0
            var mg0 = 0.0
            var slx0 = 0.0
            if has_me != 0:
                me0 = Mep[unsafe_offset=t]
            if has_mg != 0:
                mg0 = Mgp[unsafe_offset=t]
            if has_slx != 0:
                slx0 = Sp[unsafe_offset=t]

            var lon0 = 0.0
            var lat0 = 0.0
            if dist_mode == 1:
                lon0 = Lonp[unsafe_offset=t]
                lat0 = Latp[unsafe_offset=t]

            var lev = 0
            while lev < nlev:
                var wsum = 0.0
                var fsum = 0.0
                var dj = -rj
                while dj <= rj:
                    var jj = j + dj
                    if jj >= 0 and jj < ny:
                        var di_pts = -ri_loc
                        while di_pts <= ri_loc:
                            var ii: Int
                            if wrap_x != 0:
                                if repeated_lon != 0 and nx >= 2:
                                    var n_u = nx - 1
                                    var i0 = i
                                    if i == nx - 1:
                                        i0 = 0
                                    ii = (i0 + di_pts) % n_u
                                    if ii < 0:
                                        ii = ii + n_u
                                else:
                                    ii = (i + di_pts) % nx
                                    if ii < 0:
                                        ii = ii + nx
                            else:
                                ii = i + di_pts
                                if ii < 0 or ii >= nx:
                                    di_pts += 1
                                    continue

                            var d: Float64
                            var tn = jj * nx + ii
                            if dist_mode == 1:
                                d = _ez_calcdist_km(
                                    lat0,
                                    lon0,
                                    Latp[unsafe_offset=tn],
                                    Lonp[unsafe_offset=tn],
                                    earth_m,
                                )
                            else:
                                d = _hypot(Float64(di_pts), Float64(dj))

                            if d <= search_radius:
                                var ok = True
                                if has_me != 0:
                                    ok = _gate_ok(
                                        has_me,
                                        alt_max,
                                        me0,
                                        Mep[unsafe_offset=tn],
                                    )
                                if ok and has_mg != 0:
                                    ok = _gate_ok(
                                        has_mg,
                                        land_max,
                                        mg0,
                                        Mgp[unsafe_offset=tn],
                                    )
                                if ok and has_slx != 0:
                                    ok = _gate_ok(
                                        has_slx,
                                        slope_max,
                                        slx0,
                                        Sp[unsafe_offset=tn],
                                    )
                                if ok:
                                    var v = Fp[
                                        unsafe_offset = lev * ncell + tn
                                    ]
                                    if v != v:  # NaN
                                        ok = False
                                    # Spooki: currentPoint >= minValue && <= maxValue
                                    if ok and v < min_value:
                                        ok = False
                                    if ok and v > max_value:
                                        ok = False
                                if ok:
                                    var wt: Float64
                                    if kernel_mode == 1:
                                        wt = exp((-0.5 * d * d) / (smooth_h * smooth_h))
                                    else:
                                        wt = 1.0
                                    var v = Fp[
                                        unsafe_offset = lev * ncell + tn
                                    ]
                                    # Spooki float accumulate (float32 rounding).
                                    var vf = Float64(Float32(v))
                                    var wtf = Float64(Float32(wt))
                                    wsum = Float64(Float32(wsum + wtf))
                                    fsum = Float64(Float32(fsum + wtf * vf))
                            di_pts += 1
                    dj += 1

                var dst = lev * ncell + t
                # Spooki: Smax == 0 → keep original field value.
                if wsum == 0.0:
                    Op[unsafe_offset=dst] = Fp[unsafe_offset=dst]
                else:
                    Op[unsafe_offset=dst] = fsum / wsum
                lev += 1
            t += 1

    var _pi_work = 0
    while _pi_work < workers:
        work(_pi_work)
        _pi_work += 1

    _ = len(field_s)
    _ = len(out_s)
    _ = len(lon_s)
    _ = len(lat_s)
    _ = len(dx_s)
    _ = len(dy_s)
    _ = len(ri_row_s)
    _ = len(me_s)
    _ = len(mg_s)
    _ = len(slx_s)
    return out
